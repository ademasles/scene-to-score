default:
    @just --list

# Create or update the virtual environment from uv.lock
sync:
    uv sync

test:
    uv run pytest

lint:
    uv run ruff check .
    uv run ruff format --check .

fmt:
    uv run ruff format .
    uv run ruff check --fix .

typecheck:
    uv run basedpyright

# All checks run before a commit or a PR
check: lint typecheck test

# GPU availability + micro-benchmark
gpu:
    uv run python scripts/gpu_check.py

# Register this project's venv as a Jupyter kernel
kernel:
    uv run python -m ipykernel install --user --name scene-to-score

# Download the OSSL-v2 index and a seeded subset of movies; Hydra overrides go after the
# recipe name, e.g. `just download data.n_train_movies=50`
download *ARGS:
    uv run python -m scene_to_score.data.download {{ARGS}}

# Create the fixed validation-film list and print the dataset audit.
make-split *ARGS:
    uv run python -m scene_to_score.data.split {{ARGS}}

# MusicLDM from CLAP audio vectors; writes wav files and summary.json under outputs/
musicldm-smoke *ARGS:
    uv run python scripts/musicldm_smoke.py {{ARGS}}

# Cache video tokens, e.g. `just extract-video encoder=vjepa2-large max_segments=100`
extract-video *ARGS:
    uv run python -m scene_to_score.features.video {{ARGS}}

# CLAP text vectors and hidden states of the films, one folder per variant, e.g.
# `just extract-text 'variants=[full]' max_films=50`
extract-text *ARGS:
    uv run python -m scene_to_score.features.text {{ARGS}}

# Train one model, e.g. `just train fusion=early method=early-dinov2-full`
train *ARGS:
    uv run python -m scene_to_score.train {{ARGS}}

# CLAP audio vectors of the music (the targets), same subset as the video, e.g.
# `just extract-music data.n_train_movies=400 data.n_test_movies=100`
extract-music *ARGS:
    uv run python -m scene_to_score.features.music {{ARGS}}

# Late fusion of the video-only and text-only predictions (no training), e.g.
# `just late seeds=[0]`
late *ARGS:
    uv run python -m scene_to_score.late {{ARGS}}

# Regular, video_only and text_shuffled predictions of a fusion, 3 seeds. Pass the best lr and
# weight decay of the grid, e.g. `just ablate-conditions early dinov2-large lr=3e-4`
ablate-conditions fusion encoder *ARGS:
    set -e; for s in 0 1 2; do uv run python -m scene_to_score.train fusion={{fusion}} video_encoder={{encoder}} 'extra_conditions=[video_only,text_shuffled]' seed=$s method={{fusion}}-{{encoder}}-full {{ARGS}}; done

# Text variants of the best fusion, 3 seeds each. All of them read the pooled text (only `full`
# has tokens), so that the variants differ by the text alone.
ablate-text fusion encoder *ARGS:
    set -e; for v in full noyear genres synopsis; do for s in 0 1 2; do uv run python -m scene_to_score.train fusion={{fusion}} video_encoder={{encoder}} text_variant=$v text_input=pooled seed=$s method={{fusion}}-{{encoder}}-$v-pooled {{ARGS}}; done; done

# Score every prediction file (mean ± std over seeds), e.g. `just evaluate` on val, and
# `just evaluate split=test confirm_test=true` once at the end; writes outputs/eval/<split>.md
evaluate *ARGS:
    uv run python -m scene_to_score.evaluate {{ARGS}}

# Paired film-bootstrap differences and R@10 without some films, e.g.
# `just compare 'pairs=[[early-vjepa2:both,video_only-vjepa2:video_only]]'`
compare *ARGS:
    uv run python -m scene_to_score.compare {{ARGS}}

# Cross-validation folds by film on the training films, and merging the folds' predictions, e.g.
# `just cv action=folds`, then `just cv action=merge 'methods=[vj16-mean]'`
cv *ARGS:
    uv run python -m scene_to_score.cv {{ARGS}}

# Random, mean-music, untrained CLAP-text, and nearest-training-video references, e.g.
# `just baselines video_encoder=vjepa2-large text_variant=full`
baselines *ARGS:
    uv run python -m scene_to_score.evaluate mode=baselines {{ARGS}}

# Audit local external media before feature extraction; input is a manifest CSV.
audit-external *ARGS:
    uv run python -m scene_to_score.features.external mode=audit {{ARGS}}

# Extract music targets, video tokens and text features for every scene in the manifest.
extract-external *ARGS:
    uv run python -m scene_to_score.features.external mode=extract {{ARGS}}

# Predict on the external cache and write the same retrieval table as `evaluate`.
predict-external *ARGS:
    uv run python -m scene_to_score.predict_external {{ARGS}}

# Demo: an unseen mp4 in, the same video with generated music out, e.g.
# `just demo input=clip.mp4 checkpoint=outputs/ckpt/video_only-vjepa2/seed0.pt`
demo *ARGS:
    uv run python -m scene_to_score.demo {{ARGS}}
