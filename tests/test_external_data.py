import csv
import wave
from pathlib import Path

import av
import numpy as np
import pytest
import torch

from scene_to_score.data.external import make_segments, media_info, read_manifest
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
            {**_row("scene-z", "movie-z"), "video_path": "not-downloaded.mp4"},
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
    (segment,) = make_segments(scenes, segment_s=10.0)

    assert report["n_scenes"] == 1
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
