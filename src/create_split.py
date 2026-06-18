from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def create_stratified_split(
    manifest_path: Path,
    out_path: Path,
    valid_pct: float,
    seed: int,
) -> None:
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys()) if rows else []

    valid_rows = [row for row in rows if row["is_valid"] == "True"]
    by_genre: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in valid_rows:
        by_genre[row["genre"]].append(row)

    rng = random.Random(seed)
    split_by_path = {}
    for genre, genre_rows in by_genre.items():
        rng.shuffle(genre_rows)
        n_valid = max(1, round(len(genre_rows) * valid_pct))
        for i, row in enumerate(genre_rows):
            split_by_path[row["path"]] = "valid" if i < n_valid else "train"

    for row in rows:
        row["split"] = split_by_path.get(row["path"], "ignore")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames + ["split"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create stratified train/validation split.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--valid-pct", default=0.2, type=float)
    parser.add_argument("--seed", default=42, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_stratified_split(args.manifest, args.out, args.valid_pct, args.seed)


if __name__ == "__main__":
    main()
