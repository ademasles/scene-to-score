#!/usr/bin/env bash
# The V-JEPA 2 motion experiment (docs/experiments/vjepa2-motion.md): extra feature caches, five-fold
# cross-validation by film on the 400 training films, 10 runs x 5 folds x 3 seeds, then the
# pre-registered comparisons. The test set is never read (write_test=false, split=val).
#
# Steps can be run on their own: ./scripts/run_vjepa2_motion.sh extract | train | compare
# Time the dense extraction first, it is the slow part:
#   just extract-video encoder=vjepa2-large n_frames=64 batch_size=1 max_segments=50 'splits=[train]' \
#     data.n_train_movies=400 data.n_test_movies=100
# then delete the partial cache it writes (video/vjepa2-large-64f) before the full run.
set -euo pipefail

OUT=${OUT:-outputs/vjepa2-motion}
STEP=${1:-all}
FOLDS=5

extract() {
    # The 400 training films of the main results (the default subset is 20 + 5 films).
    local v=(encoder=vjepa2-large 'splits=[train]' data.n_train_movies=400 data.n_test_movies=100)
    just extract-video "${v[@]}" frame_order=shuffled
    just extract-video "${v[@]}" frame_order=frozen
    just extract-video "${v[@]}" grid=2
    just extract-video "${v[@]}" n_frames=64 batch_size="${DENSE_BATCH:-2}"
}

# run <name> <video cache> <fusion>: every fold and seed
run() {
    local name=$1 encoder=$2 fusion=$3
    for ((k = 0; k < FOLDS; k++)); do
        for seed in 0 1 2; do
            uv run python -m scene_to_score.train method="$name-fold$k" seed="$seed" \
                video_encoder="$encoder" fusion="$fusion" objective=infonce lr=3e-4 \
                weight_decay=1e-4 val_movies_file="splits/cv/fold$k.txt" \
                stop_movies_file="splits/cv/fold$(((k + 1) % FOLDS)).txt" write_test=false \
                "outputs_dir=$OUT"
        done
    done
}

train() {
    [[ -f splits/cv/fold0.txt ]] || just cv action=folds
    run dino-mean dinov2-large video_mean
    run dino-attn dinov2-large video_attn
    run vj16-mean vjepa2-large video_mean
    run vj16-attn vjepa2-large video_attn
    run vj16-shuffled-mean vjepa2-large-shuffled video_mean
    run vj16-shuffled-attn vjepa2-large-shuffled video_attn
    run vj16-frozen-mean vjepa2-large-frozen video_mean
    run vj16-grid-attn vjepa2-large-grid2 video_attn
    run vj64-mean vjepa2-large-64f video_mean
    run vj64-attn vjepa2-large-64f video_attn
}

compare() {
    local runs=(dino-mean dino-attn vj16-mean vj16-attn vj16-shuffled-mean vj16-shuffled-attn
        vj16-frozen-mean vj16-grid-attn vj64-mean vj64-attn)
    just cv action=merge "methods=[$(IFS=,; echo "${runs[*]}")]" "preds_dir=$OUT/preds"
    local v=":video_only"
    local methods=() r
    for r in "${runs[@]}"; do methods+=("$r-cv$v"); done
    just compare split=val "preds_dir=$OUT/preds" "out_dir=$OUT/eval" \
        "methods=[$(IFS=,; echo "${methods[*]}")]" \
        "pairs=[[vj16-mean-cv$v,vj16-shuffled-mean-cv$v],[vj16-mean-cv$v,vj16-frozen-mean-cv$v],\
[vj16-attn-cv$v,vj16-shuffled-attn-cv$v],[vj16-attn-cv$v,vj16-mean-cv$v],\
[dino-attn-cv$v,dino-mean-cv$v],[vj16-attn-cv$v,dino-attn-cv$v],[vj64-attn-cv$v,vj16-attn-cv$v]]"
}

case $STEP in
    extract) extract ;;
    train) train ;;
    compare) compare ;;
    all) extract && train && compare ;;
    *) echo "usage: $0 [extract|train|compare|all]" >&2; exit 2 ;;
esac
