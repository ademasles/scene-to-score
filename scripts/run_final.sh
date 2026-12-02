#!/usr/bin/env bash
# Final runs of the report: 8 methods x 3 seeds, late fusion, references and validation scores.
# Needs the cached features of the 400 + 100 film subset (see README, "Reproduce"). Takes about
# 20 minutes on an RTX 4070 Laptop. The test set is scored separately, once:
#   just evaluate split=test confirm_test=true preds_dir=outputs/final/preds out_dir=outputs/final/eval
set -euo pipefail

OUT=${OUT:-outputs/final}
COMMON=(weight_decay=1e-4 val_movies_file=splits/val_movies.txt "outputs_dir=$OUT")

train() {
    for seed in 0 1 2; do
        uv run python -m scene_to_score.train "${COMMON[@]}" seed="$seed" "$@"
    done
}

# Objectives x encoders, video only (mean of the tokens)
train method=mean-dinov2-infonce fusion=video_mean video_encoder=dinov2-large objective=infonce lr=3e-4
train method=mean-vjepa2-infonce fusion=video_mean video_encoder=vjepa2-large objective=infonce lr=3e-4
train method=mean-dinov2-cosine fusion=video_mean video_encoder=dinov2-large objective=cosine lr=1e-3
train method=mean-vjepa2-cosine fusion=video_mean video_encoder=vjepa2-large objective=cosine lr=3e-4

# Fusions with the film's text, and their ablation conditions
V=(video_encoder=vjepa2-large objective=infonce lr=3e-4)
train method=video_only-vjepa2 fusion=video_only "${V[@]}"
train method=text_only-vjepa2 fusion=text_only 'extra_conditions=[text_shuffled]' "${V[@]}"
train method=early-vjepa2 fusion=early 'extra_conditions=[video_only,text_shuffled]' "${V[@]}"
train method=cross_attn-vjepa2 fusion=cross_attn d_h=256 \
    'extra_conditions=[video_only,text_shuffled]' "${V[@]}"

# Late fusion: alpha chosen on validation, then reused for the shuffled-text condition
LATE=("preds_dir=$OUT/preds" video_method=video_only-vjepa2 text_method=text_only-vjepa2
    out_method=late-vjepa2)
uv run python -m scene_to_score.late "${LATE[@]}"
uv run python -m scene_to_score.late "${LATE[@]}" text_condition=text_shuffled \
    out_condition=text_shuffled reuse_alpha=true

# Reference predictions, then the validation table
for encoder in dinov2-large vjepa2-large; do
    uv run python -m scene_to_score.evaluate mode=baselines "preds_dir=$OUT/preds" \
        video_encoder="$encoder" val_movies_file=splits/val_movies.txt
done
uv run python -m scene_to_score.evaluate split=val "preds_dir=$OUT/preds" "out_dir=$OUT/eval"
