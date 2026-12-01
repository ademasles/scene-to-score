# scene-to-score

[![CI](https://github.com/ademasles/scene-to-score/actions/workflows/ci.yml/badge.svg)](https://github.com/ademasles/scene-to-score/actions/workflows/ci.yml)

Predict the music of a film scene in latent space, then generate it.

Multimodal (video to music) project of the Advanced Deep Learning course. The data comes from
OSSL-v2 (Kim et al., 2026): 34,343 clips from 1,812 public-domain films, with their music
separated from the dialogue, under a CC BY 4.0 licence.

The work plan is in [docs/plan.md](docs/plan.md).

## Getting started

Requirements: Linux, macOS on Apple silicon or WSL2, with git, [uv](https://docs.astral.sh/uv/)
and [just](https://just.systems) (see [Installing the tools](#installing-the-tools)). An NVIDIA
GPU speeds up compute; 8 GB is enough for development.

```bash
just sync        # create .venv from uv.lock
just gpu         # check that PyTorch sees the GPU
just check       # ruff + basedpyright + pytest
just download    # OSSL-v2 index, 20 training films and 5 test films (about 3.4 GB)
just make-split  # download the index only; create the validation-film list and print its audit
uv run pre-commit install   # once after cloning
```

Downloading everything takes 180 GB; keep that for the tech lab:

```bash
just download data.n_train_movies=null data.n_test_movies=null
```

## Installing the tools

Once per machine, no admin rights needed. Python does not need to be installed: uv downloads the
version pinned in `.python-version`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # uv, macOS and Linux
uv tool install rust-just                         # just, distributed through uv
```

On macOS with Homebrew, `brew install uv just` does the same. Then open a new terminal and check
with `uv --version` and `just --version`.

Limits depending on the machine:

- PyTorch is only published for macOS on Apple silicon (M1 and later), on macOS 14 or newer. On
  an Intel Mac, work on a Linux machine or on the tech lab.
- On a Mac there is no CUDA: code runs on the CPU. Heavy compute happens on the tech lab.
- On Linux with an NVIDIA GPU, you need a CUDA 13 compatible driver; `just gpu` checks it.

`just` is only a shortcut: each recipe in the `justfile` is a `uv run` command that can be typed
directly, for example `uv run pytest`.

## Layout

| Path | Contents |
|---|---|
| `src/scene_to_score/data/` | OSSL-v2 index (`ossl.py`) and download (`download.py`) |
| `src/scene_to_score/seed.py` | Seeding and device selection |
| `configs/` | Hydra configuration: paths, data |
| `splits/val_movies.txt` | Committed, seeded 10% validation split by training film |
| `scripts/` | One-off scripts (`gpu_check.py`) |
| `notebooks/` | Exploration; `just kernel` registers the environment with Jupyter |
| `tests/` | pytest |
| `docs/` | Project plan |
| `data/`, `outputs/` | Data and experiment outputs, ignored by git |

## Data

- Data goes to `data/`. On another machine, `export STS_DATA_DIR=/path/to/data`.
- The dataset version is pinned in `configs/data/ossl_v2.yaml` (revision of 13 August 2026).
- Clip ids look like `<film>_<index>_<start>_<end>`, with start and end in hundredths of a
  second.
- The train/test split is by film: no film appears on both sides.
- Hugging Face rate-limits anonymous downloads; `hf auth login` lifts that limit. The token stays
  out of the repository.

## Out-of-domain evaluation (C4)

External media is not downloaded automatically or committed. Prepare a CSV manifest at
`data/<dataset>/manifest.csv` with columns `scene_id,movie_id,video_path,text`; optional columns
are `audio_path,title,start_s`. Media paths are relative to the dataset root. An empty
`audio_path` uses the video's own audio stream. `text` is the provided scene text, and `start_s`
can pin the shared 10-second video/audio window; otherwise the centred window is used. Every
scene needs at least 10 seconds of both video and audio; a shorter or unreadable scene is
skipped and listed with its reason (`skipped` in the audit report, `skipped_scenes` in the cache
meta), so one bad file does not stop the benchmark.

Two differences from OSSL-v2 limit what the out-of-domain table says:

- **Targets.** `target_audio` (default `mix`) records whether the target is a music-only track
  or the full soundtrack. On Condensed Movies it is the mix, dialogue and effects included, so the
  CLAP target is not the music alone; the table title states it.
- **Text.** The models learned from the film's metadata (genres, year, synopsis); a manifest gives
  a scene description. `predict-external` therefore runs fusions on their null text (written as
  `video_only`) and refuses text-only models. `scene_text=true` adds a `scene_text` run on the
  descriptions, to be read as a separate experiment.

Audit before extraction. It reports total unique media size, stream metadata and a decoded
one-second audio RMS/peak probe; listen to representative clips to verify the audio is music
rather than speech or silence.

```bash
# Optional pilot to inspect sample audio and estimate storage before full acquisition
just audit-external max_scenes=100

# Full V2M-Bench: do not set max_scenes for extraction or the final table
just audit-external                         # all V2M-Bench rows; never subset
just extract-external

# Condensed Movies: deterministically take 100 scenes after excluding Star Wars
just audit-external dataset=condensed-movies \
  root=data/condensed-movies manifest=data/condensed-movies/manifest.csv \
  max_scenes=100 'exclude_titles=["Star Wars"]'
just extract-external dataset=condensed-movies \
  root=data/condensed-movies manifest=data/condensed-movies/manifest.csv \
  max_scenes=100 'exclude_titles=["Star Wars"]'

# Apply the OSSL-v2 checkpoints and write the regular retrieval table
just predict-external dataset=v2m-bench confirm_test=true \
  methods='[early-vjepa2-large-full,cross_attn-vjepa2-large-full]' video_encoder=vjepa2-large
```

`predict-external` requires the matching OSSL-v2 checkpoints in `outputs/ckpt/<method>/seed<k>.pt`.
The generated caches, predictions and reports live under `data/features/<dataset>/` and
`outputs/`; none are added to git. For Condensed Movies, use a manifest whose `title` column
contains the source movie titles so the Star Wars exclusion is auditable. Exclusion ignores case,
spaces and punctuation ("Star-Wars", "star_wars_iv" and "STAR WARS" are all excluded), and
`max_scenes` takes scenes one film at a time (films in a seeded order), so a 100-scene subset
covers as many films as possible.

## Demo

`just demo` scores an unseen mp4 with a trained predictor and MusicLDM. It needs the checkpoint of a
model that reads video, the training music cache (`data/features/music/clap`) and the OSSL-v2
training audio for the nearest-music references (`retrieve_k=0` skips both), and `ffmpeg` to write
the mp4 (without it, only the wav is written).

```bash
just demo input=clip.mp4 checkpoint=outputs/ckpt/video_only-vjepa2/seed0.pt
```

`notebooks/demo.ipynb` does the same step by step and plays the results: run `just kernel` once, open
it with the `scene-to-score` kernel, fill in the first cell and *Run all*.

The output folder holds `music.wav`, `<clip>_scored.mp4`, `nearest_*.wav` and `demo.json`. Keep
copyrighted clips and their outputs on your machine.

## Conventions

- Dependencies: `uv add <package>`, dev tools: `uv add --dev <package>`. Never `pip install`.
- PyTorch comes from the CUDA index declared in `pyproject.toml`.
- Every experiment is seeded and configured through Hydra; overrides go on the command line, for
  example `just download data.n_train_movies=50`.
- No data, checkpoints or secrets in git; `gitleaks` runs as a pre-commit hook.
- The pre-commit hooks also keep `uv.lock` up to date (`uv-lock`) and strip notebook outputs
  (`nbstripout`).
- Continuous integration reruns `just check` and every hook on each push to `main` and on each
  pull request.
- Code, comments and commit messages in English, following Conventional Commits.

## Licences

The code is released under the MIT licence (see [LICENSE](LICENSE)).

The OSSL-v2 data is distributed under CC BY 4.0. Cite Kim, Novack, McAuley and Dong (2026),
*Dialogue-Aware Video-to-Music Generation Using Public Domain Film Collections*,
arXiv:2608.11576.
