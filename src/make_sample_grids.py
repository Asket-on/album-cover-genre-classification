from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


def load_valid_paths(manifest_path: Path) -> dict[str, list[Path]]:
    by_genre: dict[str, list[Path]] = defaultdict(list)
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["is_valid"] == "True":
                by_genre[row["genre"]].append(Path(row["path"]))
    return by_genre


def make_grid(paths: list[Path], title: str, out_path: Path, seed: int, n: int = 25) -> None:
    rng = random.Random(seed)
    sample = rng.sample(paths, min(n, len(paths)))
    thumb_size = 120
    cols = 5
    rows = (len(sample) + cols - 1) // cols
    title_h = 28

    canvas = Image.new("RGB", (cols * thumb_size, rows * thumb_size + title_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="black")

    for i, path in enumerate(sample):
        with Image.open(path) as img:
            thumb = img.convert("RGB").resize((thumb_size, thumb_size))
        x = (i % cols) * thumb_size
        y = title_h + (i // cols) * thumb_size
        canvas.paste(thumb, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create sample contact sheets by genre.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    by_genre = load_valid_paths(args.manifest)
    for genre, paths in sorted(by_genre.items()):
        safe_name = genre.replace(" ", "_")
        make_grid(paths, genre, args.out_dir / f"{safe_name}.jpg", args.seed)
    print(f"Wrote {len(by_genre)} sample grids to {args.out_dir}")


if __name__ == "__main__":
    main()
