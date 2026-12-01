import json
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from scene_to_score.audio import write_wav
from scene_to_score.demo import (
    audio_spans,
    encode_windows,
    join,
    load_predictor,
    mux,
    nearest_training_music,
    predict,
    read_checkpoint,
    run,
    video_duration,
    windows,
)
from scene_to_score.features.cache import write_targets
from scene_to_score.train import build

TRAIN_CFG = {
    "method": "video_only-test",
    "video_encoder": "dinov2-large",
    "fusion": "video_mean",
    "d_h": 8,
    "hidden": 16,
    "dropout": 0.0,
    "n_hypotheses": 1,
}


def _write_video(path: Path, seconds: float, fps: int = 10) -> None:
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
        for i in range(round(seconds * fps)):
            image = np.full((24, 32, 3), (i * 7) % 256, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode(None))


def test_windows_cover_the_video_and_end_with_it() -> None:
    assert windows(25.0, 10.0) == [(0.0, 10.0), (10.0, 20.0), (15.0, 25.0)]
    assert windows(20.0, 10.0) == [(0.0, 10.0), (10.0, 20.0)]
    assert windows(4.0, 10.0) == [(0.0, 4.0)]
    with pytest.raises(ValueError):
        windows(0.0, 10.0)


def test_a_tiny_rest_gets_no_window_of_its_own() -> None:
    # A 10 s extract often lasts a frame more: its rest cannot hold a crossfade.
    assert windows(10.008, 10.0, 1.0) == [pytest.approx((0.008, 10.008))]
    assert audio_spans(windows(10.008, 10.0, 1.0)) == [(0.0, 10.008)]
    spans = windows(20.3, 10.0, 1.0)
    assert spans == [(0.0, 10.0), pytest.approx((10.3, 20.3))]
    assert audio_spans(spans) == [(0.0, 10.0), (10.0, 20.3)]
    assert len(windows(21.5, 10.0, 1.0)) == 3
    with pytest.raises(ValueError, match="crossfade"):
        join([np.ones(1100, np.float32)] * 2, [(0.0, 10.0), (10.0, 10.01)], 100, 0.5)


def test_audio_spans_are_back_to_back() -> None:
    assert audio_spans(windows(25.0, 10.0)) == [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0)]
    assert audio_spans(windows(20.0, 10.0)) == [(0.0, 10.0), (10.0, 20.0)]
    assert audio_spans(windows(4.0, 10.0)) == [(0.0, 4.0)]


def test_join_keeps_the_level_across_boundaries() -> None:
    rate, fade_s = 100, 0.5
    spans = audio_spans(windows(25.0, 10.0))
    n = round(10.5 * rate)
    # three uncorrelated noises of unit power, each 0.5 s longer than its span
    rng = np.random.default_rng(0)
    pieces = [rng.normal(size=n).astype(np.float32) for _ in spans]
    out = join(pieces, spans, rate, fade_s)
    assert out.shape == (2500,)
    np.testing.assert_array_equal(out[:950], pieces[0][:950])  # untouched outside the fades
    np.testing.assert_array_equal(out[2050:], pieces[2][50:500])
    # equal-power crossfade: the power stays ~1 across the boundaries (no dip, no zero)
    around = out[1000:1050] ** 2
    assert 0.5 < float(around.mean()) < 1.5


def test_join_refuses_pieces_without_a_tail() -> None:
    spans = [(0.0, 1.0), (1.0, 2.0)]
    with pytest.raises(ValueError, match="needs"):
        join([np.ones(100, np.float32), np.ones(100, np.float32)], spans, 100, 0.5)


def test_checkpoint_round_trip_and_prediction(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = build(OmegaConf.create({**TRAIN_CFG, "fusion_dropout": 0.0}), 4)
    ckpt = tmp_path / "seed0.pt"
    # The saved config predates fusion_dropout, like the checkpoints of the first runs.
    torch.save({"state_dict": model.state_dict(), "val_r10": 0.1, "config": TRAIN_CFG}, ckpt)
    loaded, cfg = load_predictor(ckpt, 4, torch.device("cpu"))
    assert cfg.method == "video_only-test"

    video = tmp_path / "clip.mp4"
    _write_video(video, 3.0)
    calls: list[int] = []

    def encoder(frames: list[np.ndarray]) -> torch.Tensor:
        calls.append(len(frames[0]))
        return torch.from_numpy(np.stack([f.reshape(len(f), -1)[:, :4] for f in frames])).float()

    spans = windows(video_duration(video), 1.0)
    tokens = encode_windows(encoder, video, spans, 4)  # type: ignore[arg-type]
    z = predict(loaded, tokens, torch.device("cpu"))
    assert z.shape == (len(spans), 512) and calls == [4] * len(spans)
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(len(spans)))


def test_checkpoint_without_config_is_refused(tmp_path: Path) -> None:
    ckpt = tmp_path / "old.pt"
    torch.save({"state_dict": {}, "val_r10": 0.1}, ckpt)
    with pytest.raises(ValueError, match="no config"):
        load_predictor(ckpt, 4, torch.device("cpu"))


def test_nearest_training_music_ranks_by_cosine(tmp_path: Path) -> None:
    bank = np.eye(3, 512, dtype=np.float32)
    write_targets(tmp_path, "train", ["1_0_0_1000@0", "2_0_0_1000@0", "3_0_0_1000@0"], bank, {})
    z = torch.from_numpy(bank[[2, 0]])
    nearest = nearest_training_music(z, tmp_path, 2)
    assert [row[0][0] for row in nearest] == ["3_0_0_1000@0", "1_0_0_1000@0"]
    assert nearest[0][0][1] == pytest.approx(1.0)


def test_mux_replaces_the_sound(tmp_path: Path) -> None:
    video, music, out = tmp_path / "v.mp4", tmp_path / "m.wav", tmp_path / "o.mp4"
    _write_video(video, 2.0)
    write_wav(music, 0.1 * np.sin(np.arange(32_000) / 5), 16_000)
    if not mux(video, music, out):
        pytest.skip("ffmpeg not installed")
    with av.open(str(out)) as container:
        assert len(container.streams.video) == 1 and len(container.streams.audio) == 1


def test_mux_keeps_every_frame_when_the_music_is_shorter(tmp_path: Path) -> None:
    video, music, out = tmp_path / "v.mp4", tmp_path / "m.wav", tmp_path / "o.mp4"
    _write_video(video, 2.0)
    write_wav(music, 0.1 * np.sin(np.arange(30_000) / 5), 16_000)  # 1.875 s
    if not mux(video, music, out):
        pytest.skip("ffmpeg not installed")
    with av.open(str(out)) as container:
        assert sum(1 for _ in container.decode(video=0)) == 20


@pytest.mark.parametrize("fusion", ["early", "cross_attn"])
def test_a_text_fusion_runs_on_the_null_text(tmp_path: Path, fusion: str) -> None:
    torch.manual_seed(0)
    train_cfg = {**TRAIN_CFG, "fusion": fusion, "d_h": 16, "fusion_dropout": 0.0}
    model = build(OmegaConf.create(train_cfg), 4, 6)
    ckpt = tmp_path / "seed0.pt"
    torch.save({"state_dict": model.state_dict(), "val_r10": 0.1, "config": train_cfg}, ckpt)
    loaded, _ = load_predictor(ckpt, 4, torch.device("cpu"))
    z = predict(loaded, torch.randn(3, 2, 4), torch.device("cpu"))
    assert z.shape == (3, 512)


def test_a_text_only_checkpoint_is_refused(tmp_path: Path) -> None:
    train_cfg = {**TRAIN_CFG, "fusion": "text_only", "d_h": 16, "fusion_dropout": 0.0}
    model = build(OmegaConf.create(train_cfg), 4, 6)
    ckpt = tmp_path / "seed0.pt"
    torch.save({"state_dict": model.state_dict(), "val_r10": 0.1, "config": train_cfg}, ckpt)
    with pytest.raises(ValueError, match="text-only"):
        read_checkpoint(ckpt)  # main calls it before loading the video encoder
    with pytest.raises(ValueError, match="text-only"):
        load_predictor(ckpt, 4, torch.device("cpu"))


def test_run_writes_the_music_and_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hydra import compose, initialize_config_dir

    torch.manual_seed(0)
    train_cfg = {**TRAIN_CFG, "fusion_dropout": 0.0}
    ckpt = tmp_path / "seed0.pt"
    weights = build(OmegaConf.create(train_cfg), 4).state_dict()
    torch.save({"state_dict": weights, "val_r10": 0.1, "config": train_cfg}, ckpt)
    video = tmp_path / "clip.mp4"
    _write_video(video, 3.0)

    def encoder(frames: list[np.ndarray]) -> torch.Tensor:
        return torch.from_numpy(np.stack([f.reshape(len(f), -1)[:, :4] for f in frames])).float()

    def generate(_pipe: object, _z: object, _negative: object, **kwargs: float) -> np.ndarray:
        return np.full((1, round(kwargs["seconds"] * 16_000)), 0.1, dtype=np.float32)

    pipe = SimpleNamespace(
        text_encoder=None,
        tokenizer=None,
        vocoder=SimpleNamespace(config=SimpleNamespace(sampling_rate=16_000)),
    )
    monkeypatch.setattr("scene_to_score.demo.load_encoder", lambda *_, **__: encoder)
    monkeypatch.setattr("scene_to_score.demo.load_pipeline", lambda *_, **__: pipe)
    monkeypatch.setattr("scene_to_score.demo.empty_text_embedding", lambda *_: None)
    monkeypatch.setattr("scene_to_score.demo.generate", generate)
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(
            config_name="demo",
            overrides=[
                *(f"input={video}", f"checkpoint={ckpt}", "device=cpu", "retrieve_k=0"),
                *("n_frames=4", "data.segment_s=1.0"),
            ],
        )

    out = tmp_path / "out"
    report = run(cfg, out)

    assert (out / "music.wav").exists() and (out / "z.npy").exists()
    assert len(report["windows"]) == 3 and report["method"] == "video_only-test"
    assert json.loads((out / "demo.json").read_text())["duration_s"] == report["duration_s"]
