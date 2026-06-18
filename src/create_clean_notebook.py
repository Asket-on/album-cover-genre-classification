from __future__ import annotations

import argparse
import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build_notebook() -> dict:
    cells = [
        md_cell(
            """# Album Cover Genre Classification

Goal: train a computer-vision model that predicts a music album genre from its cover image.

This notebook is a cleaned recovery of the unfinished Colab draft `Masterskaya_YP_DS_CV_recommendation_2024-03.ipynb`.
The original draft failed before training because it set `learn.recorder = None` before `learn.fine_tune(...)`.

Primary metric: macro F1. Accuracy is also reported, but the classes are imbalanced."""
        ),
        md_cell(
            """## 1. Setup

Run this notebook in Colab or in a local environment with the packages from `requirements.txt`.
If running in Colab, uncomment the Drive mount cell and set `DATA_ROOT` to the synced `Music_genres` folder."""
        ),
        code_cell(
            """# Colab only:
# from google.colab import drive
# drive.mount('/content/drive')"""
        ),
        code_cell(
            """from pathlib import Path
import random
from collections import defaultdict

import pandas as pd

from fastai.metrics import F1Score, Precision, Recall, accuracy
from fastai.vision.all import (
    CategoryBlock,
    ClassificationInterpretation,
    ColReader,
    ColSplitter,
    DataBlock,
    EarlyStoppingCallback,
    ImageBlock,
    Resize,
    SaveModelCallback,
    aug_transforms,
    resnet34,
    vision_learner,
)

SEED = 42
random.seed(SEED)
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp'}"""
        ),
        code_cell(
            """# The dataset may live in different places depending on Colab/Drive sync layout.
CANDIDATE_DATA_ROOTS = [
    Path('/content/drive/MyDrive/Music_genres'),
    Path('/content/drive/MyDrive/06 Education & Data/Data Projects/Music_genres'),
    Path('/content/drive/My Drive/Music_genres'),
    Path('/content/drive/My Drive/06 Education & Data/Data Projects/Music_genres'),
    Path(r'C:/Users/m5612/Мой диск/06 Education & Data/Data Projects/Music_genres'),
]

DATA_ROOT = next((path for path in CANDIDATE_DATA_ROOTS if path.exists()), None)
if DATA_ROOT is None:
    drive_roots = [Path('/content/drive/MyDrive'), Path('/content/drive/My Drive')]
    for drive_root in drive_roots:
        if drive_root.exists():
            matches = [path for path in drive_root.rglob('Music_genres') if path.is_dir()]
            if matches:
                DATA_ROOT = matches[0]
                break

if DATA_ROOT is None:
    checked = '\\n'.join(str(path) for path in CANDIDATE_DATA_ROOTS)
    raise FileNotFoundError(
        'Music_genres folder was not found. If running in Colab, mount Google Drive first. '
        'Then either move Music_genres to MyDrive or add its exact path to CANDIDATE_DATA_ROOTS.\\n\\n'
        f'Checked paths:\\n{checked}'
    )

print(f'Using dataset: {DATA_ROOT}')

PROJECT_ROOT = Path('.')
MANIFEST_PATH = PROJECT_ROOT / 'data' / 'manifest_split.csv'
MODEL_DIR = PROJECT_ROOT / 'models'
MODEL_DIR.mkdir(parents=True, exist_ok=True)"""
        ),
        md_cell(
            """## 2. Dataset Overview

The dataset has 10 genre folders. The local scan found 7820 valid PNG images, all 300x300 pixels.
The class distribution is imbalanced, so macro-averaged metrics are more informative than accuracy alone."""
        ),
        code_cell(
            """def build_manifest_split(data_root: Path, valid_pct: float = 0.2, seed: int = 42) -> pd.DataFrame:
    rows = []
    for genre_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        for path in sorted(genre_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({
                    'path': str(path),
                    'relative_path': str(path.relative_to(data_root)),
                    'filename': path.name,
                    'genre': genre_dir.name,
                    'is_valid': True,
                })

    by_genre = defaultdict(list)
    for row in rows:
        by_genre[row['genre']].append(row)

    rng = random.Random(seed)
    for genre_rows in by_genre.values():
        rng.shuffle(genre_rows)
        n_valid = max(1, round(len(genre_rows) * valid_pct))
        for i, row in enumerate(genre_rows):
            row['split'] = 'valid' if i < n_valid else 'train'

    return pd.DataFrame(rows)


if MANIFEST_PATH.exists():
    df = pd.read_csv(MANIFEST_PATH)
else:
    df = build_manifest_split(DATA_ROOT, valid_pct=0.2, seed=SEED)

df = df[(df['is_valid'].astype(str) == 'True') & df['split'].isin(['train', 'valid'])].copy()
df['is_valid_split'] = df['split'] == 'valid'

display(df.head())
print(df.shape)
display(df.groupby(['genre', 'split']).size().unstack(fill_value=0))
display(df['genre'].value_counts().to_frame('count'))"""
        ),
        code_cell(
            """majority_genre = df['genre'].value_counts().idxmax()
majority_accuracy = df['genre'].value_counts().max() / len(df)
print(f'Majority-class baseline: {majority_genre} = {majority_accuracy:.3f}')"""
        ),
        md_cell(
            """## 3. DataLoaders

The split is read from `manifest_split.csv`, so validation is reproducible and stratified.
Images are resized to 224x224 for transfer learning."""
        ),
        code_cell(
            """dblock = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_x=ColReader('path'),
    get_y=ColReader('genre'),
    splitter=ColSplitter('is_valid_split'),
    item_tfms=Resize(224),
    batch_tfms=aug_transforms(),
)

dls = dblock.dataloaders(df, bs=64)
dls.vocab"""
        ),
        code_cell("""dls.show_batch(max_n=12, figsize=(9, 9))"""),
        md_cell(
            """## 4. Training

Use `resnet34` as the recovered notebook intended, but with the modern FastAI `vision_learner` API.
Callbacks save the best model and stop if validation loss stalls."""
        ),
        code_cell(
            """learn = vision_learner(
    dls,
    resnet34,
    metrics=[
        accuracy,
        F1Score(average='macro'),
        Precision(average='macro'),
        Recall(average='macro'),
    ],
)"""
        ),
        code_cell(
            """learn.fine_tune(
    10,
    cbs=[
        SaveModelCallback(fname='best_resnet34_album_cover_genre'),
        EarlyStoppingCallback(monitor='valid_loss', patience=3),
    ],
)"""
        ),
        code_cell(
            """learn.export(MODEL_DIR / 'album_cover_genre_resnet34.pkl')
print(MODEL_DIR / 'album_cover_genre_resnet34.pkl')"""
        ),
        md_cell("""## 5. Evaluation"""),
        code_cell("""learn.recorder.plot_loss()"""),
        code_cell("""learn.show_results(max_n=12, figsize=(9, 9))"""),
        code_cell(
            """interp = ClassificationInterpretation.from_learner(learn)
interp.plot_confusion_matrix(figsize=(10, 10), dpi=120)"""
        ),
        code_cell("""interp.most_confused(min_val=3)[:20]"""),
        code_cell("""interp.plot_top_losses(12, figsize=(12, 12))"""),
        md_cell(
            """## 6. Notes For Final Report

Fill this section after training:

- Best validation accuracy:
- Best validation macro F1:
- Strongest classes:
- Weakest classes:
- Most confused genre pairs:
- Examples of visually ambiguous covers:

Recommended conclusion structure:

1. State whether the model beats the 0.190 majority-class baseline.
2. Discuss class imbalance and macro F1.
3. Explain the most frequent confusions.
4. Suggest next improvements: stronger backbone, duplicate check, top-loss relabeling, embedding recommender."""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create clean album-cover genre notebook.")
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
