# POI Data Preprocessing for Diffusion LLM Fine-tuning

Preprocessing pipeline that turns raw Foursquare check-in logs (TSMC2014 dataset)
into prompt/target training pairs for fine-tuning a diffusion LLM (LLaDA) on the
next-POI (Point of Interest) recommendation task.

## Overview

Given a user's recent check-in history, the model is trained to predict the next
venue the user will visit, represented as a `<poi_i>` token.

**Example training pair:**

```
Prompt:
You are a Point of Interest recommendation expert.
User's recent check-ins:
At Mon 09:15, user visited <poi_42> (Coffee Shop).
At Mon 12:30, user visited <poi_17> (Sandwich Place).
Current time: Mon 18:45
TASK: Predict the POI token for the user's next visit.
Answer with exactly one POI token.

Target:
<poi_103>
```

## Pipeline

The script `script/preprocess_poi_data.py` runs the following steps:

1. **Load & parse** — reads the raw tab-separated check-in logs (ISO-8859-1 encoded),
   computes local timestamps from UTC + offset.
2. **Filter sparse users/POIs** — iteratively drops users and venues below minimum
   visit thresholds until the dataset is stable.
3. **Build `<poi_i>` vocabulary** — assigns each unique venue a contiguous token index.
4. **Build POI text descriptions** — one description per venue (category + approximate
   coordinates).
5. **Build per-user chronological sequences** — sorts each user's check-ins by time.
6. **Train/val/test split** — 80/10/10 per user, chronological (no shuffling), then
   restricts val/test to users and venues seen in train.
7. **Build prompt/target pairs** — sliding window of the last `history_len` check-ins
   as the prompt, next check-in's POI token as the target.

## Setup

```bash
pip install -r requirements.txt   # if applicable; pipeline uses only the standard library
```

No external dependencies are required — the script only uses Python's standard library.

## Usage

Download the raw Foursquare TSMC2014 dataset (NYC and Tokyo check-ins) and place the
`.txt` files in `data/raw/` (not included in this repo — see [Data](#data) below).

```bash
python script/preprocess_poi_data.py \
    --input data/raw/dataset_TSMC2014_NYC.txt \
    --outdir data/processed/nyc

python script/preprocess_poi_data.py \
    --input data/raw/dataset_TSMC2014_TKY.txt \
    --outdir data/processed/tky
```

### Optional arguments

| Flag | Default | Description |
|---|---|---|
| `--min_visits_per_poi` | 10 | Minimum check-ins for a venue to be kept |
| `--min_visits_per_user` | 30 | Minimum check-ins for a user to be kept |
| `--history_len` | 5 | Number of past check-ins included in each prompt |
| `--train_frac` | 0.8 | Fraction of each user's sequence used for training |
| `--val_frac` | 0.1 | Fraction used for validation (remainder goes to test) |

## Output

Each run produces, under `--outdir`:

| File | Description |
|---|---|
| `train.jsonl` | Training prompt/target pairs |
| `val.jsonl` | Validation prompt/target pairs |
| `test.jsonl` | Test prompt/target pairs |
| `poi_vocab.json` | Mapping from venue ID to `<poi_i>` token + description |
| `stats.json` | Summary statistics (counts, sequence lengths, etc.) |

This repo includes the processed outputs for NYC and Tokyo under `data/processed/`,
ready to use for fine-tuning.

## Data

This project uses the **Foursquare TSMC2014** check-in dataset (NYC and Tokyo).
Raw input files are **not included** in this repo due to size and licensing — download
them from the original source and place them in `data/raw/` before running the script.

## Repo structure

```
.
├── script/
│   └── preprocess_poi_data.py
├── data/
│   ├── raw/            # not tracked — place original dataset files here
│   └── processed/      # generated prompt/target pairs (tracked)
└── README.md
```