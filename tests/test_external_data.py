import csv
import wave
from pathlib import Path

import av
import numpy as np
import pytest
import torch

from scene_to_score.data.external import make_segments, media_info, read_manifest, window
from scene_to_score.features.cache import Features, write_features, write_targets
from scene_to_score.features.external import audit
from scene_to_score.predict_external import external_split


def _manifest(root: Path, rows: list[dict[str, str]]) -> Path:
    path = root / "manifest.csv"
    fields = ["scene_id", "movie_id", "title", "video_path", "audio_path", "text", "start_s"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(scene: str, movie: str, title: str = "Drama") -> dict[str, str]:
    return {
        "scene_id": scene,
        "movie_id": movie,
        "title": title,
        "video_path": "video.mp4",
        "audio_path": "",
        "text": f"A scene from {title}.",
        "start_s": "",
    }


def test_read_manifest_keeps_every_scene_and_assigns_stable_compatible_ids(tmp_path: Path) -> None:
    (tmp_path / "video.mp4").write_bytes(b"video placeholder")
    manifest = _manifest(
        tmp_path,
        [
            _row("scene_2", "movie_1"),
            _row("scene_1", "movie_1"),
        ],
    )

    scenes = read_manifest(manifest, tmp_path, dataset="v2m-bench")

    assert [scene.scene_id for scene in scenes] == ["scene_1", "scene_2"]
    assert len(scenes) == 2
    assert scenes[0].audio == scenes[0].video
    assert scenes[0].clip_id == "v2m-bench-movie-1_scene-1_0_1000"


def test_manifest_can_exclude_titles_and_take_a_deterministic_condensed_subset(
    tmp_path: Path,
) -> None:
    (tmp_path / "video.mp4").write_bytes(b"video placeholder")
    manifest = _manifest(
        tmp_path,
        [
            _row("scene-c", "movie-c"),
            _row("scene-a", "movie-a"),
            _row("scene-b", "movie-b", "Star Wars: a scene"),
        ],
    )

    scenes = read_manifest(
        manifest,
        tmp_path,
        dataset="condensed-movies",
        max_scenes=2,
        exclude_titles=("Star Wars",),
    )

    assert [scene.scene_id for scene in scenes] == ["scene-a", "scene-c"]
    with pytest.raises(ValueError, match="requested 3 scenes"):
        read_manifest(
            manifest,
            tmp_path,
            dataset="condensed-movies",
            max_scenes=3,
            exclude_titles=("Star Wars",),
        )


def test_manifest_rejects_normalised_id_collisions(tmp_path: Path) -> None:
    (tmp_path / "video.mp4").write_bytes(b"video placeholder")
    manifest = _manifest(
        tmp_path,
        [_row("scene one", "movie"), _row("scene-one", "movie")],
    )

    with pytest.raises(ValueError, match="duplicate scene id after normalisation"):
        read_manifest(manifest, tmp_path, dataset="v2m-bench")


def test_unselected_scenes_do_not_need_to_be_downloaded_for_a_pilot_audit(
    tmp_path: Path,
) -> None:
    (tmp_path / "video.mp4").write_bytes(b"video placeholder")
    manifest = _manifest(
        tmp_path,
        [
            _row("scene-a", "movie-a"),
            {**_row("scene-z", "movie-a"), "video_path": "not-downloaded.mp4"},
        ],
    )

    scenes = read_manifest(manifest, tmp_path, dataset="v2m-bench", max_scenes=1)

    assert [scene.scene_id for scene in scenes] == ["scene-a"]


def test_audio_probe_reports_duration_size_and_signal(tmp_path: Path) -> None:
    path = tmp_path / "audio.wav"
    samples = np.full(16_000, 8_000, dtype="<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(samples.tobytes())

    info = media_info(path, probe_seconds=0.25)

    assert info["bytes"] == path.stat().st_size
    assert info["duration_s"] == pytest.approx(1.0)
    assert info["sample_rate"] == 16_000
    assert info["probe_rms"] == pytest.approx(8_000 / 32_768, rel=0.02)


def test_external_scene_is_audited_and_cut_to_a_centered_window(tmp_path: Path) -> None:
    video_path = tmp_path / "video.mp4"
    with av.open(str(video_path), "w") as container:
        stream = container.add_stream("mpeg4", rate=5)
        stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
        for _ in range(55):
            frame = av.VideoFrame.from_ndarray(
                np.zeros((24, 32, 3), dtype=np.uint8), format="rgb24"
            )
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))

    audio_path = tmp_path / "audio.wav"
    with wave.open(str(audio_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(np.full(176_000, 8_000, dtype="<i2").tobytes())
    manifest = _manifest(
        tmp_path,
        [
            {
                **_row("scene", "movie"),
                "video_path": video_path.name,
                "audio_path": audio_path.name,
            }
        ],
    )
    scenes = read_manifest(manifest, tmp_path, dataset="v2m-bench")

    report = audit(scenes, segment_s=10.0)
    (segment,), kept, skipped = make_segments(scenes, segment_s=10.0)

    assert report["n_scenes"] == 1 and kept == scenes and not skipped
    # A scene too short for the window is skipped, with its reason, instead of failing the run.
    short = audit(scenes, segment_s=12.0)
    assert short["n_scenes"] == 0 and "exceeds" in short["skipped"]["scene"]
    with pytest.raises(ValueError, match="no scene"):
        make_segments(scenes, segment_s=12.0)
    expected_size = video_path.stat().st_size + audio_path.stat().st_size
    assert report["total_unique_media_bytes"] == expected_size
    assert segment.start_s == pytest.approx(0.5)
    assert segment.end_s == pytest.approx(10.5)
    assert segment.segment_id.endswith("@50")


def test_external_split_uses_each_scene_caption_even_within_one_movie(tmp_path: Path) -> None:
    ids = ["v2m-film_scene-a_0_1000@0", "v2m-film_scene-b_0_1000@0"]
    clips = [segment.rsplit("@", 1)[0] for segment in ids]
    root = tmp_path / "features"
    video_dir = root / "video" / "tiny"
    write_features(
        video_dir,
        "test",
        Features(
            ids=ids,
            pooled=np.eye(2, dtype=np.float32),
            tokens=np.eye(2, dtype=np.float32)[:, None, :],
            mask=np.ones((2, 1), dtype=bool),
        ),
        {"encoder": "tiny"},
    )
    write_targets(
        root / "music" / "clap",
        "test",
        ids,
        np.eye(2, dtype=np.float32),
        {"encoder": "clap"},
    )
    write_features(
        root / "text" / "clap-full",
        "movies",
        Features(
            ids=clips,
            pooled=np.eye(2, dtype=np.float32),
            tokens=np.eye(2, dtype=np.float32)[:, None, :],
            mask=np.ones((2, 1), dtype=bool),
        ),
        {"encoder": "clap"},
    )

    split = external_split(root, "tiny", "full", "tokens", with_text=True)
    tokens, mask = split.text_batch([0, 1])
    subset_tokens, subset_mask = split.subset(np.array([1])).text_batch([0])

    assert tokens is not None and mask is not None
    assert subset_tokens is not None and subset_mask is not None
    torch.testing.assert_close(tokens[:, 0], torch.eye(2))
    torch.testing.assert_close(subset_tokens[0, 0], torch.tensor([0.0, 1.0]))


def _external_cache(root: Path) -> None:
    rng = np.random.default_rng(0)
    ids = [f"v2m-film{i}_scene-{i}_0_1000@0" for i in range(4)]
    z = rng.normal(size=(4, 512)).astype(np.float32)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    tokens = rng.normal(size=(4, 2, 8)).astype(np.float32)
    features = Features(ids, tokens.mean(1), tokens, np.ones((4, 2), dtype=bool))
    write_features(root / "video" / "tiny", "test", features, {"encoder": "tiny"})
    write_targets(root / "music" / "clap", "test", ids, z, {"target_audio": "mix"})
    text = rng.normal(size=(4, 3, 6)).astype(np.float32)
    clips = [s.rsplit("@", 1)[0] for s in ids]
    write_features(
        root / "text" / "clap-full",
        "movies",
        Features(clips, text.mean(1), text, np.ones((4, 3), dtype=bool)),
        {"encoder": "clap"},
    )


@pytest.mark.parametrize(
    ("fusion", "scene_text", "conditions"),
    [
        ("video_only", True, {"video_only"}),
        ("early", False, {"video_only"}),
        ("early", True, {"video_only", "scene_text"}),
    ],
)
def test_predict_checkpoints_uses_the_null_text_unless_asked(
    tmp_path: Path, fusion: str, scene_text: bool, conditions: set[str]
) -> None:
    from omegaconf import OmegaConf

    from scene_to_score.predict_external import predict_checkpoints
    from scene_to_score.train import build

    features = tmp_path / "features"
    _external_cache(features)
    cfg = {
        "fusion": fusion,
        "video_encoder": "tiny",
        "text_input": "tokens",
        "d_h": 16,
        "hidden": 16,
        "dropout": 0.0,
        "fusion_dropout": 0.0,
        "n_hypotheses": 1,
    }
    model = build(OmegaConf.create(cfg), 8, 6)
    ckpt = tmp_path / "ckpt" / "m" / "seed0.pt"
    ckpt.parent.mkdir(parents=True)
    torch.save({"state_dict": model.state_dict(), "val_r10": 0.1, "config": cfg}, ckpt)
    rows = predict_checkpoints(
        features_dir=features,
        checkpoint_dir=tmp_path / "ckpt",
        preds_dir=tmp_path / "preds",
        methods=["m"],
        seeds=[0],
        video_encoder="tiny",
        text_variant="full",
        device_name="cpu",
        scene_text=scene_text,
    )
    assert {row["condition"] for row in rows} == conditions


def test_predict_checkpoints_refuses_a_text_only_model(tmp_path: Path) -> None:
    from omegaconf import OmegaConf

    from scene_to_score.predict_external import predict_checkpoints
    from scene_to_score.train import build

    features = tmp_path / "features"
    _external_cache(features)
    cfg = {
        "fusion": "text_only",
        "video_encoder": "tiny",
        "text_input": "tokens",
        "d_h": 16,
        "hidden": 16,
        "dropout": 0.0,
        "fusion_dropout": 0.0,
        "n_hypotheses": 1,
    }
    ckpt = tmp_path / "ckpt" / "t" / "seed0.pt"
    ckpt.parent.mkdir(parents=True)
    state = build(OmegaConf.create(cfg), 8, 6).state_dict()
    torch.save({"state_dict": state, "val_r10": 0.1, "config": cfg}, ckpt)
    with pytest.raises(ValueError, match="text-only"):
        predict_checkpoints(
            features_dir=features,
            checkpoint_dir=tmp_path / "ckpt",
            preds_dir=tmp_path / "preds",
            methods=["t"],
            seeds=[0],
            video_encoder="tiny",
            text_variant="full",
            device_name="cpu",
        )


def test_exclusion_ignores_case_spaces_and_punctuation(tmp_path: Path) -> None:
    (tmp_path / "video.mp4").write_bytes(b"video placeholder")
    manifest = _manifest(
        tmp_path,
        [
            _row("s1", "movie-a"),
            _row("s2", "movie-b", "Star-Wars: Episode IV"),
            _row("s3", "star_wars_iv", ""),
            _row("s4", "movie-c", "STAR  WARS"),
        ],
    )
    scenes = read_manifest(manifest, tmp_path, dataset="cm", exclude_titles=("Star Wars",))
    assert [scene.scene_id for scene in scenes] == ["s1"]


def test_a_subset_covers_as_many_films_as_it_can(tmp_path: Path) -> None:
    (tmp_path / "video.mp4").write_bytes(b"video placeholder")
    rows = [_row(f"{film}-{i}", film) for film in ("a", "b", "c") for i in range(3)]
    manifest = _manifest(tmp_path, rows)
    scenes = read_manifest(manifest, tmp_path, dataset="cm", max_scenes=3)
    assert sorted(scene.movie_id for scene in scenes) == ["a", "b", "c"]
    again = read_manifest(manifest, tmp_path, dataset="cm", max_scenes=5)
    assert [s.scene_id for s in again] == sorted(s.scene_id for s in again)
    assert len({s.movie_id for s in again}) == 3


def test_two_films_with_the_same_slug_are_refused(tmp_path: Path) -> None:
    (tmp_path / "video.mp4").write_bytes(b"video placeholder")
    manifest = _manifest(tmp_path, [_row("s1", "Film A"), _row("s2", "Film-A")])
    with pytest.raises(ValueError, match="count as one film"):
        read_manifest(manifest, tmp_path, dataset="cm")


def test_probe_reads_the_window_of_a_stereo_track(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    rate = 16_000
    mono = np.concatenate([np.zeros(rate), np.full(rate, 8_000)]).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(np.repeat(mono, 2).tobytes())  # interleaved L, R

    start = media_info(path, probe_seconds=0.5)
    window_info = media_info(path, start_s=1.0, probe_seconds=0.5)

    assert start["probe_rms"] == pytest.approx(0.0)
    assert start["probe_seconds"] == pytest.approx(0.5)
    assert window_info["probe_rms"] == pytest.approx(8_000 / 32_768, rel=0.02)
    assert window_info["channels"] == 2


def test_an_unreadable_video_is_skipped_not_fatal(tmp_path: Path) -> None:
    (tmp_path / "video.mp4").write_bytes(b"not a video at all")
    manifest = _manifest(tmp_path, [_row("broken", "movie")])
    (scene,) = read_manifest(manifest, tmp_path, dataset="v2m-bench")
    start, reason = window(scene, 10.0)
    assert start is None and reason
    report = audit([scene], segment_s=10.0)
    assert report["n_scenes"] == 0 and "broken" in report["skipped"]


def test_predict_checkpoints_only_reads_the_test_split(tmp_path: Path) -> None:
    from scene_to_score.predict_external import predict_checkpoints

    with pytest.raises(ValueError, match="only has a test split"):
        predict_checkpoints(
            features_dir=tmp_path,
            checkpoint_dir=tmp_path,
            preds_dir=tmp_path,
            methods=["m"],
            seeds=[0],
            video_encoder="tiny",
            text_variant="full",
            split_name="val",
        )
