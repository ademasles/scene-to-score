from pathlib import Path

import av
import numpy as np
import pytest
import torch
from transformers import Dinov2Config, Dinov2Model, VJEPA2Config, VJEPA2Model

from scene_to_score.data.ossl import parse_clip_id, segment_clip
from scene_to_score.features.cache import read_features, write_features
from scene_to_score.features.video import (
    EncoderSpec,
    VideoEncoder,
    cache_name,
    chunks,
    extract,
    extract_resumable,
    frame_times,
    order_frames,
    pool_tubelets,
    preprocess,
    sample_frames,
)

FPS = 10


def _write_video(path: Path, seconds: float, size: tuple[int, int] = (64, 48)) -> None:
    """Frame i is a flat grey image of level 10 i (mod 260), so frames can be identified."""
    width, height = size
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"qscale": "1"}
        for i in range(round(seconds * FPS)):
            image = np.full((height, width, 3), (i * 10) % 260, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


def _frame_index(frame: np.ndarray) -> int:
    level = float(frame.mean())
    return int(np.argmin([abs(level - 10 * i) for i in range(26)]))


def test_frame_times_are_bin_centres() -> None:
    segment = segment_clip(parse_clip_id("1_0_0_2000", "train"), 10.0, 10.0)[1]
    assert frame_times(segment, 4) == [11.25, 13.75, 16.25, 18.75]


def test_sample_frames_picks_the_nearest_frame(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    _write_video(path, 2.5)
    frames = sample_frames(path, [0.0, 0.31, 0.74, 1.5, 2.49])
    assert frames.shape == (5, 48, 64, 3) and frames.dtype == np.uint8
    assert [_frame_index(f) for f in frames] == [0, 3, 7, 15, 24]


def test_sample_frames_gray_repeats_luma_and_rejects_unsorted(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    _write_video(path, 1.0)
    gray = sample_frames(path, [0.5], gray=True)
    assert (gray[..., 0] == gray[..., 1]).all() and (gray[..., 1] == gray[..., 2]).all()
    with pytest.raises(ValueError, match="sorted"):
        sample_frames(path, [0.5, 0.1])


def test_preprocess_crops_and_normalises() -> None:
    frames = torch.full((2, 3, 48, 64, 3), 255, dtype=torch.uint8)
    x = preprocess(frames, resize=32, crop=28)
    assert x.shape == (2, 3, 3, 28, 28)
    expected = (1 - 0.485) / 0.229
    assert x[0, 0, 0].mean().item() == pytest.approx(expected, rel=1e-3)


def _dinov2() -> VideoEncoder:
    torch.manual_seed(0)
    config = Dinov2Config(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        mlp_ratio=2,
        image_size=28,
        patch_size=14,
    )
    spec = EncoderSpec("tiny", "dinov2", resize=32, crop=28)
    return VideoEncoder(Dinov2Model(config), spec, torch.device("cpu"))


def _vjepa2(grid: int = 1) -> VideoEncoder:
    torch.manual_seed(0)
    config = VJEPA2Config(
        patch_size=8,
        crop_size=32,
        frames_per_clip=4,
        tubelet_size=2,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        mlp_ratio=2.0,
        pred_hidden_size=16,
        pred_num_hidden_layers=1,
        pred_num_attention_heads=2,
        pred_mlp_ratio=2.0,
    )
    spec = EncoderSpec("tiny", "vjepa2", resize=36, crop=32)
    return VideoEncoder(VJEPA2Model(config), spec, torch.device("cpu"), grid)


@pytest.mark.parametrize(("make", "n_tokens"), [(_dinov2, 4), (_vjepa2, 2)])
def test_encoders_return_one_token_per_frame_or_tubelet(make, n_tokens: int) -> None:
    encoder = make()
    frames = np.random.default_rng(0).integers(0, 255, (3, 4, 48, 64, 3), dtype=np.uint8)
    tokens = encoder(frames)
    assert tokens.shape == (3, n_tokens, 32)
    assert tokens.dtype == torch.float32 and torch.isfinite(tokens).all()


def test_extract_writes_the_cache_format(tmp_path: Path) -> None:
    clip = parse_clip_id("5_0_0_2500", "train")
    video = clip.video_path(tmp_path)
    video.parent.mkdir(parents=True)
    _write_video(video, 25.0)
    segments = segment_clip(clip, 10.0, 5.0)  # 4 overlapping segments, one decoding pass
    features, seconds = extract(_dinov2(), tmp_path, segments, n_frames=4, batch_size=2)
    assert features.ids == [s.segment_id for s in segments]
    assert features.tokens is not None and features.tokens.shape == (4, 4, 32)
    assert features.tokens.dtype == np.float16  # the cache dtype, kept from the first batch
    np.testing.assert_allclose(
        features.pooled, features.tokens.mean(1, dtype=np.float32), rtol=1e-5
    )
    assert seconds > 0
    write_features(tmp_path / "cache", "train", features, {"encoder": "tiny"})
    assert read_features(tmp_path / "cache", "train").ids == features.ids


def test_extract_batches_clips_of_different_resolutions(tmp_path: Path) -> None:
    segments = []
    for clip_id, size in [("5_0_0_1000", (64, 48)), ("6_0_0_1000", (80, 32))]:
        clip = parse_clip_id(clip_id, "train")
        clip.video_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
        _write_video(clip.video_path(tmp_path), 10.0, size)
        segments += segment_clip(clip, 10.0, 10.0)
    features, _ = extract(_dinov2(), tmp_path, segments, n_frames=4, batch_size=2)
    assert features.tokens is not None and features.tokens.shape == (2, 4, 32)


def test_pool_tubelets_averages_each_grid_cell() -> None:
    # 2 tubelets of 4 x 4 patches, time outermost then rows then columns, as V-JEPA 2 emits them
    patches = torch.arange(2 * 16, dtype=torch.float32).reshape(1, 32, 1)
    whole = pool_tubelets(patches, 1, 2, 4)
    torch.testing.assert_close(whole.flatten(), torch.tensor([7.5, 23.5]))
    cells = pool_tubelets(patches, 1, 2, 4, grid=2).flatten()
    # first tubelet: top-left cell holds patches 0, 1, 4, 5, top-right 2, 3, 6, 7, ...
    torch.testing.assert_close(cells[:4], torch.tensor([2.5, 4.5, 10.5, 12.5]))
    torch.testing.assert_close(cells[4:], cells[:4] + 16)


def test_order_frames_shuffles_or_freezes_a_segment() -> None:
    frames = np.arange(8).reshape(8, 1, 1, 1)
    rng = np.random.default_rng(0)
    assert order_frames(frames, "ordered", rng) is frames
    shuffled = order_frames(frames, "shuffled", rng).ravel()
    assert sorted(shuffled) == list(range(8)) and shuffled.tolist() != list(range(8))
    again = order_frames(frames, "shuffled", np.random.default_rng(0)).ravel()
    np.testing.assert_array_equal(shuffled, again)  # same seed, same permutation
    assert order_frames(frames, "frozen", rng).ravel().tolist() == [4] * 8
    with pytest.raises(ValueError, match="frame_order"):
        order_frames(frames, "reversed", rng)


def test_vjepa2_grid_keeps_space_per_tubelet() -> None:
    frames = np.random.default_rng(0).integers(0, 255, (3, 4, 48, 64, 3), dtype=np.uint8)
    tokens = _vjepa2(grid=2)(frames)
    assert tokens.shape == (3, 2 * 4, 32)
    torch.testing.assert_close(tokens.reshape(3, 2, 4, 32).mean(2), _vjepa2()(frames))
    with pytest.raises(ValueError, match="not divisible"):
        _vjepa2(grid=3)
    with pytest.raises(ValueError, match="only kept for V-JEPA 2"):
        VideoEncoder(_dinov2().model, EncoderSpec("t", "dinov2", 32, 28), torch.device("cpu"), 2)


def test_extract_frozen_frames_give_identical_tokens(tmp_path: Path) -> None:
    clip = parse_clip_id("5_0_0_1000", "train")
    clip.video_path(tmp_path).parent.mkdir(parents=True)
    _write_video(clip.video_path(tmp_path), 10.0)
    segments = segment_clip(clip, 10.0, 10.0)
    frozen, _ = extract(
        _dinov2(), tmp_path, segments, n_frames=4, batch_size=2, frame_order="frozen"
    )
    ordered, _ = extract(_dinov2(), tmp_path, segments, n_frames=4, batch_size=2)
    assert frozen.tokens is not None and ordered.tokens is not None
    np.testing.assert_array_equal(frozen.tokens[0], np.repeat(frozen.tokens[0, :1], 4, axis=0))
    assert not np.array_equal(ordered.tokens[0, 0], ordered.tokens[0, 1])


def test_chunks_keep_whole_clips() -> None:
    clips = [parse_clip_id(f"{m}_0_0_3000", "train") for m in range(4)]
    segments = [s for clip in clips for s in segment_clip(clip, 10.0, 10.0)]  # 3 per clip
    sizes = [len(c) for c in chunks(segments, 4)]
    assert sizes == [6, 6]  # never cut inside a clip
    assert [len(c) for c in chunks(segments, 1)] == [3, 3, 3, 3]
    assert [s for c in chunks(segments, 100) for s in c] == segments


def test_extract_resumes_from_saved_chunks(tmp_path: Path) -> None:
    segments = []
    for m in range(3):
        clip = parse_clip_id(f"{m}_0_0_2000", "train")
        clip.video_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
        _write_video(clip.video_path(tmp_path), 20.0)
        segments += segment_clip(clip, 10.0, 10.0)
    parts = tmp_path / "parts"
    args = {"chunk_segments": 2, "n_frames": 4, "batch_size": 3, "frame_order": "shuffled"}
    full, seconds = extract_resumable(_dinov2(), tmp_path, segments, parts, **args)
    assert full.ids == [s.segment_id for s in segments] and seconds is not None
    assert sorted(p.name for p in parts.iterdir()) == [
        "part00000.npz",
        "part00001.npz",
        "part00002.npz",
    ]

    (parts / "part00001.npz").unlink()  # a run killed before its second chunk was saved
    resumed, _ = extract_resumable(_dinov2(), tmp_path, segments, parts, **args)
    assert full.tokens is not None and resumed.tokens is not None
    np.testing.assert_array_equal(resumed.tokens, full.tokens)  # same shuffles after a resume

    loaded, none = extract_resumable(_dinov2(), tmp_path, segments, parts, **args)
    assert none is None and loaded.ids == full.ids
    other, _ = extract_resumable(_dinov2(), tmp_path, segments[2:], parts, **args)
    assert other.ids == full.ids[2:]  # saved chunks of other segments are encoded again


def test_cache_name_marks_every_variant() -> None:
    assert cache_name("vjepa2-large", 16, "ordered", 1, False) == "vjepa2-large"
    assert cache_name("vjepa2-large", 64, "ordered", 1, False) == "vjepa2-large-64f"
    assert cache_name("vjepa2-large", 16, "shuffled", 2, True) == "vjepa2-large-shuffled-grid2-gray"
    assert cache_name("dinov2-large", 16, "ordered", 1, True) == "dinov2-large-gray"


def test_extract_video_config_composes() -> None:
    from hydra import compose, initialize_config_dir

    from scene_to_score.features.video import ENCODERS

    configs = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base=None):
        cfg = compose(config_name="extract_video", overrides=["encoder=vjepa2-large"])
    assert cfg.encoder in ENCODERS
    assert cfg.n_frames % 2 == 0  # V-JEPA 2 tubelets of 2 frames
    assert cfg.device == "cuda"  # never fall back to the CPU silently
    assert cfg.frame_order == "ordered" and cfg.grid == 1  # the main results' features
    assert cfg.chunk_segments > 0
