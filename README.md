# catalogue

This repo is the public catalogue index for the BusyHands dataset.

The dataset recordings and metadata are governed by the BH-CL-1.0 licence in this repo (see LICENSE-BH-CL-1.0.md).

The full dataset lives on Hugging Face under the BusyHands org.

## How clips get here

`pipeline/run.py` runs every 30 minutes in GitHub Actions (`.github/workflows/pipeline.yml`):

1. Every uploaded clip gets hand tracking (MediaPipe, 21 points per hand, every frame). Reviewers see how often hands were visible.
2. When a clip is approved, it is published to the Hugging Face dataset in its own commit: the video without sound or phone metadata, the hand landmarks as parquet, and a metadata row crediting the contributor.
3. A clip that stops being approved is removed from the dataset.
4. `catalogue/clips.jsonl` and `catalogue/stats.json` in this repo are updated to match.
