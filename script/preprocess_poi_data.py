"""
POI Data Preprocessing Pipeline
================================
Builds prompt/target training pairs for fine-tuning a diffusion LLM (LLaDA)
on next-POI recommendation, from the raw Foursquare TSMC2014 check-in logs.

Input format (tab-separated, no header, ISO-8859 encoded):
    user_id, venue_id, venue_category_id, venue_category_name,
    latitude, longitude, utc_offset_minutes, utc_timestamp

Pipeline steps:
    1. Load & parse
    2. Filter sparse users/POIs
    3. Build <poi_i> vocabulary
    4. Build POI text descriptions
    5. Build per-user chronological sequences
    6. Train/val/test split (80/10/10, per user, chronological)
    7. Build prompt/target pairs

Usage:
    python preprocess_poi_data.py --input dataset_TSMC2014_NYC.txt --city NYC --outdir out_nyc
    python preprocess_poi_data.py --input dataset_TSMC2014_TKY.txt --city TKY --outdir out_tky
"""

import argparse
import json
import os
from datetime import datetime, timedelta
from collections import defaultdict, Counter

COLUMNS = [
    "user_id", "venue_id", "venue_category_id", "venue_category_name",
    "lat", "lon", "utc_offset_min", "utc_timestamp",
]

TIMESTAMP_FORMAT = "%a %b %d %H:%M:%S %z %Y"


# ---------------------------------------------------------------------------
# Step 1: Load & parse
# ---------------------------------------------------------------------------
def load_checkins(path):
    """Parse the raw TSV file into a list of dicts with proper types."""
    records = []
    with open(path, "r", encoding="ISO-8859-1") as f:
        for line_num, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != len(COLUMNS):
                # Skip malformed lines rather than crash the whole pipeline
                continue
            row = dict(zip(COLUMNS, parts))
            try:
                utc_dt = datetime.strptime(row["utc_timestamp"], TIMESTAMP_FORMAT)
                offset_min = int(row["utc_offset_min"])
                local_dt = utc_dt + timedelta(minutes=offset_min)
            except Exception:
                continue
            records.append({
                "user_id": row["user_id"],
                "venue_id": row["venue_id"],
                "category_id": row["venue_category_id"],
                "category_name": row["venue_category_name"],
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "utc_dt": utc_dt,
                "local_dt": local_dt,
            })
    return records


# ---------------------------------------------------------------------------
# Step 2: Filtering
# ---------------------------------------------------------------------------
def filter_checkins(records, min_visits_per_poi=10, min_visits_per_user=30):
    """Iteratively drop sparse POIs and users until stable (mirrors H-RLPOI protocol)."""
    recs = records
    while True:
        poi_counts = Counter(r["venue_id"] for r in recs)
        user_counts = Counter(r["user_id"] for r in recs)

        kept = [
            r for r in recs
            if poi_counts[r["venue_id"]] >= min_visits_per_poi
            and user_counts[r["user_id"]] >= min_visits_per_user
        ]

        if len(kept) == len(recs):
            break
        recs = kept
    return recs


# ---------------------------------------------------------------------------
# Step 3: Build <poi_i> vocabulary
# ---------------------------------------------------------------------------
def build_poi_vocab(records):
    """Assign each unique venue_id a contiguous <poi_i> token index."""
    unique_venues = sorted(set(r["venue_id"] for r in records))
    venue_to_idx = {v: i for i, v in enumerate(unique_venues)}
    return venue_to_idx


def poi_token(idx):
    return f"<poi_{idx}>"


# ---------------------------------------------------------------------------
# Step 4: Build POI text descriptions
# ---------------------------------------------------------------------------
def build_poi_descriptions(records, venue_to_idx):
    """
    One description per unique venue: category + approximate coordinates.
    Uses the most common category_name observed for that venue (in case of
    inconsistent category strings across rows).
    """
    venue_categories = defaultdict(Counter)
    venue_coords = {}
    for r in records:
        venue_categories[r["venue_id"]][r["category_name"]] += 1
        venue_coords[r["venue_id"]] = (r["lat"], r["lon"])

    descriptions = {}
    for venue_id, idx in venue_to_idx.items():
        category = venue_categories[venue_id].most_common(1)[0][0]
        lat, lon = venue_coords[venue_id]
        token = poi_token(idx)
        text = (
            f"{token}: A venue categorized as \"{category}\", "
            f"located at approximately ({lat:.4f}, {lon:.4f})."
        )
        descriptions[venue_id] = {
            "poi_token": token,
            "poi_index": idx,
            "category": category,
            "lat": lat,
            "lon": lon,
            "description": text,
        }
    return descriptions


# ---------------------------------------------------------------------------
# Step 5: Build per-user chronological sequences
# ---------------------------------------------------------------------------
def build_user_sequences(records):
    by_user = defaultdict(list)
    for r in records:
        by_user[r["user_id"]].append(r)
    for user_id in by_user:
        by_user[user_id].sort(key=lambda r: r["utc_dt"])
    return by_user


# ---------------------------------------------------------------------------
# Step 6: Train/val/test split (80/10/10, per user, chronological)
# ---------------------------------------------------------------------------
def split_user_sequences(user_sequences, train_frac=0.8, val_frac=0.1):
    train, val, test = {}, {}, {}
    for user_id, seq in user_sequences.items():
        n = len(seq)
        n_train = max(1, int(n * train_frac))
        n_val = max(0, int(n * val_frac))
        train[user_id] = seq[:n_train]
        val[user_id] = seq[n_train:n_train + n_val]
        test[user_id] = seq[n_train + n_val:]
    return train, val, test


def restrict_to_known_entities(split_seqs, known_users, known_venues):
    """Drop check-ins referencing venues/users not seen in train (Step 6 cont.)."""
    restricted = {}
    for user_id, seq in split_seqs.items():
        if user_id not in known_users:
            continue
        filtered = [r for r in seq if r["venue_id"] in known_venues]
        if filtered:
            restricted[user_id] = filtered
    return restricted


# ---------------------------------------------------------------------------
# Step 7: Build prompt/target pairs
# ---------------------------------------------------------------------------
def build_prompt_target_pairs(user_sequences, poi_descriptions, history_len=5):
    """
    For each position i >= 1 in a user's sequence, build:
        prompt  = last `history_len` check-ins (as POI tokens + local time) + current time
        target  = the POI token of the next check-in
    """
    examples = []
    for user_id, seq in user_sequences.items():
        for i in range(1, len(seq)):
            history = seq[max(0, i - history_len):i]
            target_record = seq[i]

            history_lines = []
            for r in history:
                desc = poi_descriptions[r["venue_id"]]
                ts = r["local_dt"].strftime("%a %H:%M")
                history_lines.append(f"At {ts}, user visited {desc['poi_token']} ({desc['category']}).")

            current_ts = target_record["local_dt"].strftime("%a %H:%M")
            target_desc = poi_descriptions[target_record["venue_id"]]

            prompt = (
                "You are a Point of Interest recommendation expert.\n"
                "User's recent check-ins:\n"
                + "\n".join(history_lines) + "\n"
                f"Current time: {current_ts}\n"
                "TASK: Predict the POI token for the user's next visit.\n"
                "Answer with exactly one POI token."
            )
            target = target_desc["poi_token"]

            examples.append({
                "user_id": user_id,
                "prompt": prompt,
                "target": target,
            })
    return examples


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------
def run_pipeline(input_path, outdir, min_visits_per_poi=10, min_visits_per_user=30,
                  history_len=5, train_frac=0.8, val_frac=0.1):
    os.makedirs(outdir, exist_ok=True)

    print(f"[1/7] Loading {input_path} ...")
    records = load_checkins(input_path)
    print(f"      Parsed {len(records)} raw check-ins.")

    print(f"[2/7] Filtering (min_visits_per_poi={min_visits_per_poi}, "
          f"min_visits_per_user={min_visits_per_user}) ...")
    filtered = filter_checkins(records, min_visits_per_poi, min_visits_per_user)
    n_users = len(set(r["user_id"] for r in filtered))
    n_venues = len(set(r["venue_id"] for r in filtered))
    print(f"      Kept {len(filtered)} check-ins, {n_users} users, {n_venues} POIs.")

    print("[3/7] Building <poi_i> vocabulary ...")
    venue_to_idx = build_poi_vocab(filtered)
    print(f"      Vocabulary size: {len(venue_to_idx)} POI tokens.")

    print("[4/7] Building POI text descriptions ...")
    poi_descriptions = build_poi_descriptions(filtered, venue_to_idx)

    print("[5/7] Building per-user chronological sequences ...")
    user_sequences = build_user_sequences(filtered)
    seq_lens = [len(s) for s in user_sequences.values()]
    print(f"      {len(user_sequences)} users, avg seq len "
          f"{sum(seq_lens) / len(seq_lens):.1f}, min {min(seq_lens)}, max {max(seq_lens)}.")

    print("[6/7] Splitting train/val/test (80/10/10 per user, chronological) ...")
    train_seqs, val_seqs, test_seqs = split_user_sequences(user_sequences, train_frac, val_frac)

    known_users = set(train_seqs.keys())
    known_venues = set(r["venue_id"] for seq in train_seqs.values() for r in seq)
    val_seqs = restrict_to_known_entities(val_seqs, known_users, known_venues)
    test_seqs = restrict_to_known_entities(test_seqs, known_users, known_venues)
    print(f"      Train users: {len(train_seqs)}, Val users: {len(val_seqs)}, "
          f"Test users: {len(test_seqs)}")

    print(f"[7/7] Building prompt/target pairs (history_len={history_len}) ...")
    train_examples = build_prompt_target_pairs(train_seqs, poi_descriptions, history_len)
    val_examples = build_prompt_target_pairs(val_seqs, poi_descriptions, history_len)
    test_examples = build_prompt_target_pairs(test_seqs, poi_descriptions, history_len)
    print(f"      Train examples: {len(train_examples)}, "
          f"Val examples: {len(val_examples)}, Test examples: {len(test_examples)}")

    # --- Save outputs ---
    def save_jsonl(path, examples):
        with open(path, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    save_jsonl(os.path.join(outdir, "train.jsonl"), train_examples)
    save_jsonl(os.path.join(outdir, "val.jsonl"), val_examples)
    save_jsonl(os.path.join(outdir, "test.jsonl"), test_examples)

    with open(os.path.join(outdir, "poi_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(
            {venue_id: poi_descriptions[venue_id] for venue_id in venue_to_idx},
            f, ensure_ascii=False, indent=2,
        )

    stats = {
        "raw_checkins": len(records),
        "filtered_checkins": len(filtered),
        "n_users_after_filter": n_users,
        "n_pois_after_filter": n_venues,
        "vocab_size": len(venue_to_idx),
        "train_users": len(train_seqs),
        "val_users": len(val_seqs),
        "test_users": len(test_seqs),
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "test_examples": len(test_examples),
        "avg_seq_len": sum(seq_lens) / len(seq_lens),
        "min_seq_len": min(seq_lens),
        "max_seq_len": max(seq_lens),
    }
    with open(os.path.join(outdir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"\nDone. Outputs written to: {outdir}/")
    print(f"  - train.jsonl, val.jsonl, test.jsonl  (prompt/target pairs)")
    print(f"  - poi_vocab.json                      (venue_id -> <poi_i> + description)")
    print(f"  - stats.json                          (pipeline summary stats)")

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="POI data preprocessing pipeline")
    parser.add_argument("--input", required=True, help="Path to raw TSMC2014 .txt file")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--min_visits_per_poi", type=int, default=10)
    parser.add_argument("--min_visits_per_user", type=int, default=30)
    parser.add_argument("--history_len", type=int, default=5)
    parser.add_argument("--train_frac", type=float, default=0.8)
    parser.add_argument("--val_frac", type=float, default=0.1)
    args = parser.parse_args()

    run_pipeline(
        input_path=args.input,
        outdir=args.outdir,
        min_visits_per_poi=args.min_visits_per_poi,
        min_visits_per_user=args.min_visits_per_user,
        history_len=args.history_len,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
    )
