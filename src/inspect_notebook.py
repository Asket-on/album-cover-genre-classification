from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def first_lines(text: str, n: int = 3) -> str:
    lines = [line.strip() for line in text.strip().splitlines()[:n]]
    return " | ".join(lines)


def inspect_notebook(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    lines = [
        f"path: {path}",
        f"cells: {len(cells)}",
        f"nbformat: {nb.get('nbformat')}.{nb.get('nbformat_minor')}",
        f"kernelspec: {nb.get('metadata', {}).get('kernelspec')}",
        f"language: {nb.get('metadata', {}).get('language_info')}",
        "",
        "HEADINGS:",
    ]

    for i, cell in enumerate(cells):
        if cell.get("cell_type") != "markdown":
            continue
        source = "".join(cell.get("source", []))
        for line in source.splitlines():
            if re.match(r"^#{1,6}\s+", line.strip()):
                lines.append(f"{i:03d}: {line.strip()}")

    lines.extend(["", "CODE CELLS:"])
    for i, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        execution_count = cell.get("execution_count")
        outputs = len(cell.get("outputs", []))
        preview = first_lines(source)
        lines.append(f"{i:03d}: exec={execution_count} outputs={outputs} :: {preview[:220]}")

    return "\n".join(lines)


def dump_sources(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    lines = []
    for i, cell in enumerate(nb.get("cells", [])):
        source = "".join(cell.get("source", []))
        lines.extend(
            [
                f"--- CELL {i:03d} {cell.get('cell_type')} exec={cell.get('execution_count')} ---",
                source,
                "",
            ]
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize notebook structure.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--sources", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    print(dump_sources(args.path) if args.sources else inspect_notebook(args.path))


if __name__ == "__main__":
    main()
