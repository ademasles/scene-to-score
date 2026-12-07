# Does V-JEPA 2 bring motion to the music prediction?

Pre-registration, written and committed before any run. Results are added at the end, below the
line, without changing what is above it.

## Why

In the main results, V-JEPA 2 and DINOv2 tie on test (+0.1 point of R@10, interval [−0.9, +1.3]).
That tie does not show that motion is useless, because the pipeline barely lets motion through:

- 16 frames over 10 s, so 0.62 s between frames, while the checkpoint
  (`vjepa2-vitl-fpc64-256`) was trained on dense 64-frame clips;
- the 256 patch tokens of each time step are averaged over space at extraction;
- the 8 time steps are averaged again before the head, so their order is lost.

The 33 validation films were also too few to separate the encoders (+5.0 points, interval
[−1.5, +10.9]).

## Questions

1. **Does V-JEPA 2 use the order of the frames at all?** Same model and head, with the 16 frames in
   order, shuffled within the segment, or frozen (the middle frame repeated 16 times).
2. **Does the pooling hide what it encodes?** A learned attentive probe over the tokens (one
   query, learned position embedding), against the mean of the tokens.
3. **Does it need denser frames?** 64 frames over the 10 s (32 time steps) against 16.

## Hypotheses

- **H1.** Shuffled and frozen frames lower V-JEPA 2's R@10 against frames in order.
- **H2.** The attentive probe raises V-JEPA 2's R@10 over the mean, by more than it raises
  DINOv2's.
- **H3.** With the attentive probe, 64 frames beat 16 frames.

If H1 fails, the encoder does not use temporal information in this setup, and H2 and H3 are read
as pooling and density effects only.

## Protocol

- **The test set is not used.** It was scored once for the main results; nothing here reads it.
- **Five-fold cross-validation by film** on the 400 training films of the main results. Fold k is
  evaluated, fold k + 1 drives early stopping, the other three train the model (240 films). Every
  film is evaluated once, so the comparison rests on 400 films instead of 33. Folds are drawn once
  with seed 0 and committed under `splits/cv/`.
- **Seeds**: 3 per fold.
- **Metric**: between-film R@10 on the middle segment of each clip, pooled over the five folds.
  Candidates are the clips of the other films, among all 400 films.
- **Uncertainty**: paired film bootstrap (`just compare`), hits averaged over seeds, 5,000 draws.
  A difference is established when its 95 % interval excludes 0.
- **Training**: unchanged from the main results (InfoNCE, AdamW, learning rate 3e-4, weight decay
  1e-4, batch 512, at most 100 epochs, patience 10), video only.
- **Probe**: tokens normalised and projected to 256 dimensions, a learned position embedding per
  token index, one learned query attending over the tokens with 4 heads, then the same MLP head as
  every other model.

| Run | Encoder | Frames | Order | Tokens | Pooling |
|---|---|---|---|---|---|
| `dino-mean` | DINOv2-L | 16 | in order | 16 CLS | mean |
| `dino-attn` | DINOv2-L | 16 | in order | 16 CLS | probe |
| `vj16-mean` | V-JEPA 2-L | 16 | in order | 8 time steps | mean |
| `vj16-attn` | V-JEPA 2-L | 16 | in order | 8 time steps | probe |
| `vj16-shuffled-mean` | V-JEPA 2-L | 16 | shuffled | 8 | mean |
| `vj16-shuffled-attn` | V-JEPA 2-L | 16 | shuffled | 8 | probe |
| `vj16-frozen-mean` | V-JEPA 2-L | 16 | frozen | 8 | mean |
| `vj16-grid-attn` | V-JEPA 2-L | 16 | in order | 8 × 2 × 2 (space kept on a 2 × 2 grid) | probe |
| `vj64-mean` | V-JEPA 2-L | 64 | in order | 32 time steps | mean |
| `vj64-attn` | V-JEPA 2-L | 64 | in order | 32 time steps | probe |

Pre-registered comparisons: `vj16-mean − vj16-shuffled-mean`, `vj16-mean − vj16-frozen-mean`,
`vj16-attn − vj16-shuffled-attn` (H1); `vj16-attn − vj16-mean`, `dino-attn − dino-mean`,
`vj16-attn − dino-attn` (H2); `vj64-attn − vj16-attn` (H3). Anything else is exploratory and
reported as such.

## How to run

```bash
just cv action=folds                          # splits/cv/fold0.txt ... fold4.txt, then commit them
./scripts/run_vjepa2_motion.sh extract        # shuffled, frozen, 2 x 2 grid and 64-frame caches
./scripts/run_vjepa2_motion.sh train          # 10 runs x 5 folds x 3 seeds, val predictions only
./scripts/run_vjepa2_motion.sh compare        # merges the folds, then the comparisons above
```

The new caches are written next to the existing ones: `video/vjepa2-large-shuffled`,
`-frozen`, `-grid2` and `-64f` (train split only). The table and the intervals land in
`outputs/vjepa2-motion/eval/compare_val.md`.

## Results

Run on 6-7 December 2026, code `9a0fffa`, folds `d98f206`, all 150 runs completed. Nothing above
this section was changed after the runs.

Between-film R@10 pooled over the five folds: 7,222 clips of 400 films, chance 0.14 %. Each clip
competes with the clips of the 399 other films, so the scores are lower than on the 33 validation
films of the main results (13 %, chance 1.6 %); relative to chance they are comparable.

| Run | R@10 (%) |
|---|---|
| `dino-mean` | 1.0 ± 0.1 |
| `dino-attn` | 0.9 ± 0.0 |
| `vj16-mean` | 1.0 ± 0.1 |
| `vj16-attn` | 0.9 ± 0.0 |
| `vj16-shuffled-mean` | 0.8 ± 0.0 |
| `vj16-shuffled-attn` | 0.8 ± 0.2 |
| `vj16-frozen-mean` | 0.6 ± 0.1 |
| `vj16-grid-attn` | 0.9 ± 0.0 |
| `vj64-mean` | 1.0 ± 0.1 |
| `vj64-attn` | 0.9 ± 0.0 |

Pre-registered comparisons, paired film bootstrap (points of R@10, 95 % interval):

| Difference | Hypothesis | R@10 | Interval |
|---|---|---|---|
| `vj16-mean − vj16-shuffled-mean` | H1 | +0.2 | [−0.0, +0.4] |
| `vj16-mean − vj16-frozen-mean` | H1 | **+0.4** | **[+0.1, +0.6]** |
| `vj16-attn − vj16-shuffled-attn` | H1 | +0.1 | [−0.1, +0.2] |
| `vj16-attn − vj16-mean` | H2 | −0.1 | [−0.3, +0.1] |
| `dino-attn − dino-mean` | H2 | −0.1 | [−0.2, +0.1] |
| `vj16-attn − dino-attn` | H2 | −0.0 | [−0.3, +0.2] |
| `vj64-attn − vj16-attn` | H3 | +0.1 | [−0.1, +0.2] |

**H1 is not supported.** Frozen frames cost 0.4 points, on every fold. But shuffling the frames,
which keeps the same images and only breaks their order, costs 0.2 points with the mean and 0.1
with the probe, and both intervals reach zero. A single repeated frame shows less of
the scene than 16 different frames, which would hurt an image encoder too, so the frozen control
alone does not show that V-JEPA 2 uses motion.

**H2 is not supported.** The attentive probe does no better than the mean, for V-JEPA 2 or for
DINOv2, and keeping a 2 × 2 grid of space changes nothing (`vj16-grid-attn` 0.9 %).

**H3 is not supported.** 64 frames do as well as 16, with the mean or the probe.

So in this setup the video model's temporal information does not show in the music prediction:
V-JEPA 2 ties with DINOv2, as on the test set of the main results, and its order, density and
pooling of frames make no measurable difference. What the predictor uses is closer to what the
scene looks like than to how it moves.

Diagnostics:

- No run collapses: the mean pairwise cosine of the predictions is 0.04 to 0.06, against 0.46
  between the true musics.
- The best epoch on the early-stopping fold is usually between 1 and 5; frozen frames sometimes
  peak at epoch 0, before any useful training.
- The scores are small in absolute terms (about 1 % against 0.14 % for chance), and so are the
  differences: an effect under about 0.3 points cannot be ruled out.
