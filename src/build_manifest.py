from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def iter_image_paths(data_root: Path):
    for genre_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        for path in sorted(genre_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield genre_dir.name, path


def inspect_image(path: Path) -> dict[str, object]:
    try:
        with Image.open(path) as img:
            return {
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
                "is_valid": True,
                "error": "",
            }
    except Exception as exc:  # noqa: BLE001 - preserve exact failure reason in manifest
        return {
            "width": "",
            "height": "",
            "mode": "",
            "is_valid": False,
            "error": type(exc).__name__ + ": " + str(exc),
        }


def build_manifest(data_root: Path, out_path: Path) -> None:
    rows = []
    for genre, path in iter_image_paths(data_root):
        info = inspect_image(path)
        rows.append(
            {
                "path": str(path),
                "filename": path.name,
                "genre": genre,
                "relative_path": str(path.relative_to(data_root)),
                **info,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "path",
                "relative_path",
                "filename",
                "genre",
                "width",
                "height",
                "mode",
                "is_valid",
                "error",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build album-cover dataset manifest.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_manifest(args.data_root, args.out)


if __name__ == "__main__":
    main()
