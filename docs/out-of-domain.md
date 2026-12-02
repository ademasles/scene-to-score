# Out-of-domain evaluation

This pipeline is implemented, unit-tested and was piloted on 61 OSSL-v2 validation scenes, but
it was not run for the results in [results.md](results.md): neither V2M-Bench nor Condensed
Movies was downloaded.

## Manifest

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
