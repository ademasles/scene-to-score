# Results

All numbers come from the final runs of 30 November 2026 (code at `c17ca55`, script
[`scripts/run_final.sh`](../scripts/run_final.sh)). The test set was scored once, with every
setting frozen beforehand.

## Protocol

- **Data.** 500 films of OSSL-v2: 400 training films, of which the 33 on the fixed validation
  list ([`splits/val_movies.txt`](../splits/val_movies.txt)) are held out, and 100 test films.
  Clips are cut into 10 s segments: 17,862 for training and validation, 4,863 for test.
- **Task.** From a segment's video (and, for fusions, its film's text), predict the CLAP vector
  of its music.
- **Metric.** Between-film R@10. Each clip is represented by its middle segment. The candidates
  of a query are its own music and the music of every clip from other films; clips of the same
  film are left out. Ties get their average rank. Chance is 1.57 % on validation (693 clips,
  33 films) and 0.49 % on test (2,111 clips, 100 films).
- **Seeds.** 3 per method; tables give the mean ± standard deviation over seeds.
- **Uncertainty.** Differences between methods use a paired film bootstrap: hits are averaged
  over seeds per clip, then films are resampled with all their clips (5,000 draws). This
  interval reflects the choice of films, not the variance between seeds.
- **Training.** AdamW, learning rate 3e-4 (1e-3 for the DINOv2 cosine loss), weight decay 1e-4,
  batch 512, at most 100 epochs, early stopping on validation R@10 with a patience of 10. The
  learning rate and weight decay come from a small grid on the video-only model.
- **Hypothesis, written before the runs.** Mid fusion beats video alone, and permuting the
  texts between films removes the gain.

## Main table

R@10 in %, between films.

| Method | Validation | Test | Test without film 858 |
|---|---|---|---|
| Mid fusion (video + text) | 14.5 ± 0.6 | 5.8 ± 0.1 | 3.0 ± 0.2 |
| Cross-attention (video queries, text keys) | 14.9 ± 0.9 | 5.8 ± 1.0 | 2.9 ± 0.8 |
| Late fusion (α from validation: 0.9, 0.8, 1.0) | 12.8 ± 0.6 | 5.2 ± 0.3 | 2.7 ± 0.3 |
| Video only, V-JEPA 2, InfoNCE | 13.0 ± 0.3 | 5.2 ± 0.4 | 2.6 ± 0.2 |
| Text only | 4.4 ± 0.3 | 2.8 ± 0.9 | 1.1 ± 0.4 |
| Mid fusion, texts permuted between films | 10.7 ± 0.9 | 4.5 ± 0.6 | 1.9 ± 0.4 |
| Cross-attention, texts permuted | 9.6 ± 1.2 | 3.8 ± 1.5 | 1.7 ± 0.1 |
| Mean of V-JEPA 2 tokens, InfoNCE | 13.1 ± 1.1 | 5.3 ± 0.2 | 2.6 ± 0.6 |
| Mean of DINOv2 tokens, InfoNCE | 8.1 ± 0.1 | 5.2 ± 0.4 | 2.8 ± 0.3 |
| Mean of V-JEPA 2 tokens, cosine loss | 8.5 ± 0.7 | 3.5 ± 1.2 | 1.9 ± 0.1 |
| Mean of DINOv2 tokens, cosine loss | 6.5 ± 0.2 | 4.4 ± 1.4 | 1.7 ± 0.6 |
| Nearest training video (V-JEPA 2 / DINOv2) | 5.3 / 4.3 | 4.7 / 4.2 | 1.4 / 0.9 |
| CLAP text of the film, zero-shot | 6.9* | 0.6 | 0.6 |
| Mean training music | 1.7 | 0.5 | 0.5 |
| Random | 1.7 | 0.6 | 0.6 |
| Chance | 1.6 | 0.5 | 0.5 |

\* 67 % of these hits come from one film; its film-bootstrap interval is [1.3, 13.7].

"Video only" is the `video_only` fusion (it does not read the text; the learned mask token
belongs to `mid` and `cross_attn`);
"mean of tokens" is the `video_mean` reference. Both read V-JEPA 2 and train with InfoNCE.

The `evaluate` reports also give R@1, R@5, median rank, MRR, a per-film R@10 and an intra-film
R@10. On test, mid fusion has R@1 = 2.4 %, a median rank of 525 out of about 2,000
candidates, and an MRR of 0.038.

## Paired differences

R@10 differences in points, with their 95 % film-bootstrap interval. **Bold**: significant, the interval
excludes 0.

| Difference | Validation | Test | Test without film 858 |
|---|---|---|---|
| Mid − video only | +1.5 [−1.3, +4.1] | +0.6 [−0.5, +1.9] | +0.4 [−0.8, +1.7] |
| Cross-attention − video only | +1.9 [−0.9, +5.0] | +0.6 [−0.5, +1.7] | +0.3 [−0.8, +1.4] |
| Mid − mid with permuted texts | **+3.8 [+1.5, +6.9]** | **+1.3 [+0.3, +2.7]** | **+1.1 [+0.1, +2.5]** |
| Cross-attention − permuted texts | **+5.3 [+2.3, +8.5]** | **+2.0 [+0.5, +3.9]** | **+1.2 [+0.2, +2.3]** |
| Cross-attention − mid | +0.4 [−2.1, +3.1] | −0.1 [−0.9, +0.6] | −0.1 [−0.9, +0.7] |
| InfoNCE − cosine loss (V-JEPA 2) | **+4.6 [+2.5, +6.4]** | **+1.9 [+0.1, +4.8]** | **+0.8 [+0.0, +1.5]** |
| V-JEPA 2 − DINOv2 (InfoNCE) | +5.0 [−1.5, +10.9] | +0.1 [−0.9, +1.3] | −0.2 [−1.0, +0.7] |

## What the results say

1. **The hypothesis is half confirmed.** The fusions read the text: with the real text they beat
   the same model given another film's text, on validation and on test. But their gain over
   video alone (+0.6 point on test) is within the noise.
2. **The cosine loss collapses; InfoNCE does not.** With the $1-\cos$ loss, predictions look alike:
   their mean pairwise cosine similarity is 0.77 on validation and 0.78 on test, against 0.51 and 0.49
   between the true musics. Their cosine to the target (0.66 for V-JEPA 2) is no better than
   that of the mean training music (0.68). InfoNCE spreads its predictions further than the true
   musics (pairwise cosine 0.04 to 0.07 for the video-only models) and ranks better.
3. **V-JEPA 2 and DINOv2 tie on test.** V-JEPA 2 leads on validation, but the lead does not hold
   on 100 test films. The comparison does not isolate motion: the two encoders differ in
   training data and objective, resolution (256 against 224) and number of tokens. We also feed
   V-JEPA 2 only 16 frames over 10 s (it was trained on 64-frame clips), average its patch tokens
   over space, then average its 8 time steps. A pre-registered follow-up lifts these limits on 400 films
   in cross-validation ([`experiments/vjepa2-motion.md`](experiments/vjepa2-motion.md)):
   shuffling the frames, 64 frames or an attentive probe make no measurable difference.
4. **Late fusion adds nothing**: α lands between 0.8 and 1, so it is almost the video model.
5. **The text alone is weak.** It describes the whole film, not the scene, so every scene of a
   film gets the same text.

## Data leakage

After scoring the test set, we found that test film 858 is training film 258: the same YouTube
video, uploaded twice in OSSL-v2. 81 % of its segments have a music within cosine 0.97 of a
training music, and it accounts for 51 % of mid fusion's test hits. Without it, the test
R@10 of every trained model is roughly halved (the references barely move), but all the
conclusions above stay the same.

OSSL-v2 has 23 groups of duplicate films (same IMDb id; 21 with the same YouTube video), 7 of
which straddle its train and test splits or our validation list: 3 train-test (83/533, 258/858,
782/1067) and 4 train-validation (204/1411, 912/1219, 1324/1640, and a group of nine uploads,
595 to 603). In our subset, two are present: 258/858 (train-test) and 204/1411 (train-validation).

`just make-split` now lists these groups and the evaluation copies to leave out.

We kept the official numbers and report the test without film 858 beside them, rather than
retraining after having seen the test. The fix for future work is to deduplicate OSSL-v2 by film
before splitting.

## Compute

RTX 4070 Laptop (8 GB), WSL2, data on an external SSD.

| Step | Time | Peak GPU memory |
|---|---|---|
| Download, 500 films | 49 GB, 1 to 2 h | — |
| DINOv2-L features | 0.21 s per segment | 1.9 GB |
| V-JEPA 2-L features | 0.17 s per segment | 1.8 GB |
| CLAP music targets | 0.09 s per segment | 2.3 GB |
| CLAP text, 4 variants × 1,812 films | about 30 s | — |
| One training run (one seed) | 15 s (video only) to 3 min (cross-attention) | — |
| All 24 final runs, late fusion, references and validation table | about 20 min | — |
| Demo, 10 s of video (200 diffusion steps) | 23 to 31 s | 1.4 to 2.0 GB |

GPU memory peaks were sampled with `nvidia-smi`, so they are lower bounds.

## Not done

- **Out-of-domain evaluation.** The V2M-Bench and Condensed Movies pipeline exists
  ([`docs/out-of-domain.md`](out-of-domain.md)) but was not run.
- **Listening test.** All measures are taken on the predicted vector, before MusicLDM.
- **Multi-hypothesis head** (`n_hypotheses` > 1), **text variants** (`just ablate-text`) and
  **grayscale video**: implemented, not run for the report.

## Reproduce

```bash
scripts/run_final.sh                                  # 24 runs, late fusion, references, validation
just evaluate split=test confirm_test=true \
  preds_dir=outputs/final/preds out_dir=outputs/final/eval   # once

# Paired differences (here on test, without film 858)
just compare split=test confirm_test=true preds_dir=outputs/final/preds \
  out_dir=outputs/final/eval 'exclude_movies=[858]' \
  'pairs=[[mid-vjepa2:both,video_only-vjepa2:video_only],[mid-vjepa2:both,mid-vjepa2:text_shuffled],[mean-vjepa2-infonce:video_only,mean-vjepa2-cosine:video_only],[mean-vjepa2-infonce:video_only,mean-dinov2-infonce:video_only]]'
```

The paired intervals above were computed with the same procedure before `just compare` existed;
a rerun can move their bounds by a few tenths of a point, from the bootstrap draws alone.

The mid fusion was called `early` until December 2026: the runs of this report were saved as
`early-vjepa2`, and `fusion=early` still loads those checkpoints.
