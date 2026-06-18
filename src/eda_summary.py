from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def load_rows(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows: list[dict[str, str]]) -> str:
    counts = Counter(row["genre"] for row in rows)
    valid_counts = Counter(row["genre"] for row in rows if row["is_valid"] == "True")
    invalid = [row for row in rows if row["is_valid"] != "True"]

    dims_by_genre: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    modes = Counter()
    for row in rows:
        if row["is_valid"] == "True":
            dims_by_genre[row["genre"]][(row["width"], row["height"])] += 1
            modes[row["mode"]] += 1

    lines = [
        "# EDA Summary",
        "",
        "## Class Balance",
        "",
        "| Genre | Files | Valid files |",
        "|---|---:|---:|",
    ]
    for genre, count in sorted(counts.items()):
        lines.append(f"| {genre} | {count} | {valid_counts[genre]} |")

    majority_genre, majority_count = counts.most_common(1)[0]
    total = sum(counts.values())
    lines.extend(
        [
            "",
            f"Total files: {total}.",
            f"Majority-class baseline: {majority_genre} = {majority_count / total:.3f}.",
            "",
            "## Image Modes",
            "",
            "| Mode | Count |",
            "|---|---:|",
        ]
    )
    for mode, count in sorted(modes.items()):
        lines.append(f"| {mode} | {count} |")

    lines.extend(["", "## Most Common Dimensions", ""])
    for genre in sorted(dims_by_genre):
        top_dims = ", ".join(
            f"{width}x{height} ({count})"
            for (width, height), count in dims_by_genre[genre].most_common(5)
        )
        lines.append(f"- {genre}: {top_dims}")

    lines.extend(
        [
            "",
            "## Invalid Files",
            "",
            f"Invalid files: {len(invalid)}",
        ]
    )
    for row in invalid[:20]:
        lines.append(f"- `{row['relative_path']}`: {row['error']}")

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a Markdown EDA summary from manifest CSV.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.manifest)
    summary = summarize(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(summary, encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
