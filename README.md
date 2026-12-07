# scene-to-score

[![CI](https://github.com/ademasles/scene-to-score/actions/workflows/ci.yml/badge.svg)](https://github.com/ademasles/scene-to-score/actions/workflows/ci.yml)

**Predict the music of a film scene in latent space, then generate it.**

Given 10 seconds of a film, the model predicts a vector in CLAP's music space: frozen video
features (V-JEPA 2 or DINOv2), optionally fused with the film's text, go through a small trained
head. The vector is scored by retrieval, without generating anything: is the scene's real music
among its 10 nearest neighbours? For listening, the same vector conditions a frozen MusicLDM,
which writes 10 s of music.

Multimodal project of the Advanced Deep Learning course at Mines Nancy, on OSSL-v2 (Kim et al.,
2026): 1,812 public-domain films with their music separated from the dialogue.

```mermaid
flowchart LR
    V[10 s of video<br/>16 frames] --> E[V-JEPA 2-L or DINOv2-L<br/>frozen]
    T[Film metadata<br/>genres, year, synopsis] --> C[CLAP text<br/>frozen]
    E --> F[Fusion + MLP head<br/>trained]
    C --> F
    F --> Z[ẑ in CLAP music space<br/>512-d]
    Z --> R[Retrieval among<br/>~2,000 real musics]
    Z --> G[MusicLDM<br/>frozen] --> W[10 s of music]
    M[Real music of the segment] --> CA[CLAP audio<br/>frozen] --> Y[Target z]
    Y -. "InfoNCE or 1 − cos" .-> F
```

## Results

Between-film Recall@10 (R@10: is the real music among the 10 nearest of the prediction?) on 100
unseen test films (2,111 clips, chance 0.5 %), mean ± std over 3 seeds.
Full tables, paired differences and diagnostics: [docs/results.md](docs/results.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/results-dark.svg">
  <img alt="Test R@10 per method against chance, and paired differences with their 95 % intervals" src="docs/figures/results-light.svg">
</picture>

| Method | Validation | Test | Test without film 858 |
|---|---|---|---|
| Mid fusion, video + text | 14.5 ± 0.6 | **5.8 ± 0.1** | **3.0 ± 0.2** |
| Cross-attention, video + text | 14.9 ± 0.9 | **5.8 ± 1.0** | 2.9 ± 0.8 |
| Video only (V-JEPA 2, InfoNCE) | 13.0 ± 0.3 | 5.2 ± 0.4 | 2.6 ± 0.2 |
| Mid fusion, texts permuted between films | 10.7 ± 0.9 | 4.5 ± 0.6 | 1.9 ± 0.4 |
| Video only, cosine loss ($1-\cos$) | 8.5 ± 0.7 | 3.5 ± 1.2 | 1.9 ± 0.1 |
| Text only | 4.4 ± 0.3 | 2.8 ± 0.9 | 1.1 ± 0.4 |
| Chance | 1.6 | 0.5 | 0.5 |

What we can claim, from paired film-bootstrap intervals:

- **InfoNCE beats the cosine loss**, which collapses onto the mean music: its predictions are more alike
  (pairwise cosine similarity 0.78) than the real musics are (0.49).
- **The fusions read the text**: the real text beats another film's text (+1.3 to +2.0 points on
  test). But their gain over video alone (+0.6) is within the noise.
- **V-JEPA 2 and DINOv2 tie on test**, although V-JEPA 2 led on the 33 validation films. A
  pre-registered follow-up on 400 films finds no use of motion either: shuffled frames, 64 frames
  instead of 16 or an attentive probe change nothing measurable
  ([docs/experiments/vjepa2-motion.md](docs/experiments/vjepa2-motion.md)).

**Data leakage, found after scoring the test.** Test film 858 is the same YouTube video as
training film 258, a duplicate inside OSSL-v2, and it holds half of the test hits. We report the
test with and without it; all conclusions hold without it. See
[docs/results.md](docs/results.md#data-leakage).

## Listen

Two 10 s clips of *Out West* (1918, public domain), a test film never seen in training. The
music is generated from the video alone: V-JEPA 2 features, the InfoNCE head, then MusicLDM
(seed 0). The original soundtrack, added by the uploader of this silent film, is on
[YouTube](https://www.youtube.com/watch?v=1flP1bDj7vQ).

https://github.com/user-attachments/assets/6ab72a9e-6b0e-414d-8694-595f60fee2df

https://github.com/user-attachments/assets/0a2f6729-7c53-4f99-8c09-56e665de6de6

These clips were picked among the successes: for both, the real music is the nearest of about
2,000 candidates from other films. Only 3.3 % of test clips (seed 0, without the duplicated film)
have their real music in the top 10, so they show what the model does when it works, not how
often it does.

## Quick start

Requirements: Linux, WSL2 or macOS on Apple silicon, with git, [uv](https://docs.astral.sh/uv/)
and [just](https://just.systems). An NVIDIA GPU with 8 GB is enough for everything, including
feature extraction and the demo.

```bash
just sync        # create .venv from uv.lock
just gpu         # check that PyTorch sees the GPU
just check       # ruff + basedpyright + pytest
uv run pre-commit install   # once after cloning
```

### Demo on your own clip

`just demo` scores an unseen mp4 with a trained predictor and MusicLDM: about 30 s of compute
and at most 2 GB of GPU memory for 10 s of video. The original sound track is dropped; longer
videos are cut into 10 s windows joined by a 0.5 s equal-power crossfade.

```bash
just demo input=clip.mp4 checkpoint=outputs/final/ckpt/video_only-vjepa2/seed0.pt
```

It needs `ffmpeg` to write the mp4 (otherwise only the wav), the training music cache
(`data/features/music/clap`) and the OSSL-v2 training audio for the nearest training musics
(`retrieve_k=0` skips them). The output folder holds `music.wav`, `<clip>_scored.mp4`,
`nearest_*.wav` and `demo.json`. [`notebooks/demo.ipynb`](notebooks/demo.ipynb) does the same
step by step: run `just kernel` once, open it with the `scene-to-score` kernel, fill in the
first cell and *Run all*. Keep copyrighted clips and their outputs on your machine.

## Reproduce

Each step caches its output under `data/features/`, so later steps run in minutes.

```bash
SUBSET="data.n_train_movies=400 data.n_test_movies=100"

# 1. Data: OSSL-v2 index and the 400 + 100 film subset (49 GB)
just download $SUBSET

# 2. Frozen features (about 2 h in total on an RTX 4070 Laptop)
just extract-video encoder=dinov2-large $SUBSET
just extract-video encoder=vjepa2-large $SUBSET
just extract-music $SUBSET   # CLAP vectors of the music: the targets
just extract-text            # CLAP text of every film, 4 variants

# 3. Training, late fusion, references and validation table (about 20 min)
scripts/run_final.sh

# 4. Once, at the end
just evaluate split=test confirm_test=true \
  preds_dir=outputs/final/preds out_dir=outputs/final/eval
just compare split=test confirm_test=true preds_dir=outputs/final/preds \
  out_dir=outputs/final/eval 'pairs=[[mid-vjepa2:both,video_only-vjepa2:video_only]]'
```

The whole dataset is 180 GB: `just download data.n_train_movies=null data.n_test_movies=null`.
Hugging Face rate-limits anonymous downloads (`hf auth login` lifts it); on networks where its
Xet transfer is blocked, set `HF_HUB_DISABLE_XET=1`.
[`notebooks/colab_extract.ipynb`](notebooks/colab_extract.ipynb) runs the extraction on Colab.

## How it works

| Step | Choice | Why |
|---|---|---|
| Unit | 10 s segments of each clip, no overlap; evaluation on the middle segment of each clip | CLAP encodes 10 s of audio and MusicLDM generates 10 s; every OSSL-v2 clip lasts at least 10.1 s |
| Video | 16 frames per segment. V-JEPA 2-L: patch tokens averaged over space, 8 time steps × 1,024. DINOv2-L: CLS token of each frame, 16 × 1,024 | Video encoder against a strong image encoder, same frames |
| Text | CLAP text of the film's metadata (genres, year, synopsis), 143 tokens × 768 | OSSL-v2 publishes no subtitles or transcripts |
| Target | CLAP audio vector of the segment's music, 512-d, from the checkpoint shipped with MusicLDM | The predicted vector can condition MusicLDM directly (`prompt_embeds`) |
| Fusions | `video_only` (video only, the text is not read), `text_only`, `mid` (pooled video and text concatenated after the frozen encoders), `cross_attn` (video queries over text, 2 layers, d = 256), `late` (α z_video + (1 − α) z_text, α chosen on validation) | Modality dropout (p = 0.3): a learned mask token replaces the text, so `mid` and `cross_attn` run without it |
| Objectives | Symmetric InfoNCE with a learned temperature; or cosine loss, mean of $1-\cos(\hat z, z)$ | A scene admits several musics: the cosine loss is expected to average them |
| Evaluation | Between-film R@10, R@1, R@5, median rank, MRR; seeds averaged; paired film bootstrap | Clips of a film are not independent, so films are resampled |

Every model trains on cached features in seconds to minutes; only the fusion and the head are
trained.

## Layout

| Path | Contents |
|---|---|
| `src/scene_to_score/data/` | OSSL-v2 index and segments (`ossl.py`), download, validation split, external manifests |
| `src/scene_to_score/features/` | Frozen encoders and the on-disk cache: video, CLAP music, CLAP text, external scenes |
| `src/scene_to_score/fusion.py`, `heads.py`, `losses.py` | Fusions, prediction head, InfoNCE and cosine losses |
| `src/scene_to_score/train.py` | Training on cached features, conditions (`both`, `video_only`, `text_shuffled`) |
| `src/scene_to_score/late.py` | Late fusion of two prediction sets |
| `src/scene_to_score/evaluate.py`, `metrics.py`, `compare.py` | Retrieval metrics, references, paired comparisons |
| `src/scene_to_score/generation.py`, `demo.py`, `audio.py` | MusicLDM from CLAP vectors, end-to-end demo |
| `src/scene_to_score/predict_external.py` | Checkpoints applied to an out-of-domain cache |
| `configs/` | Hydra configuration, one file per entry point |
| `scripts/` | `run_final.sh` (final runs), `gpu_check.py`, `musicldm_smoke.py` |
| `splits/val_movies.txt` | Fixed validation list: 10 % of the official training films, seed 1 |
| `notebooks/` | Colab extraction and the demo |
| `docs/` | [Results](docs/results.md), [out-of-domain evaluation](docs/out-of-domain.md), [initial plan](docs/plan.md) |
| `tests/` | pytest, CPU only, on toy data |
| `data/`, `outputs/` | Data, caches, predictions, checkpoints; ignored by git |

## Limitations

- 500 of the 1,812 films, 33 validation films; one film can weigh a fifth of the validation clips.
- Old films: 62 % of OSSL-v2 dates from the 1930s and 1940s, under 2 % from after 1980. Transfer
  to recent colour films is not measured.
- The music was separated from the dialogue by the dataset authors' model; some effects and
  voices remain.
- CLAP both defines the target and measures the result; no listening test was run.
- Settings were tuned on the video-only model, which slightly favours it against the fusions.
- OSSL-v2 contains duplicate films across its splits (above).

## Conventions

- Dependencies with `uv add` (dev tools: `uv add --dev`), never `pip install`. PyTorch comes from
  the CUDA index declared in `pyproject.toml`; on macOS it comes from PyPI and runs on the CPU.
- Every run is seeded and configured through Hydra; overrides go on the command line.
- No data, checkpoints or secrets in git; pre-commit runs ruff, gitleaks, `uv-lock` and
  `nbstripout`. CI runs `just check` and every hook on each push to `main` and each pull request.
- Code, comments and commits in English, following Conventional Commits.

## Team

- Anton Demasles ([@ademasles](https://github.com/ademasles)): representations and predictor,
  objectives, collapse analysis, integration.
- Abel De Muizon ([@Argodm](https://github.com/Argodm)): text features, fusions, modality
  dropout, ablations.
- Esteban Tarin ([@OriGiNaLGet9](https://github.com/OriGiNaLGet9)): data, evaluation, MusicLDM,
  demo.

## Licences and citation

The code is released under the MIT licence (see [LICENSE](LICENSE)).

The OSSL-v2 data is distributed under CC BY 4.0. Cite Kim, Novack, McAuley and Dong (2026),
*Dialogue-Aware Video-to-Music Generation Using Public Domain Film Collections*,
arXiv:2608.11576. The pretrained encoders and MusicLDM keep their own licences.
