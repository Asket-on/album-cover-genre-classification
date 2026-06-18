from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from fastai.metrics import F1Score, Precision, Recall, accuracy
from fastai.vision.all import (
    CategoryBlock,
    ColReader,
    ColSplitter,
    DataBlock,
    EarlyStoppingCallback,
    ImageBlock,
    Resize,
    SaveModelCallback,
    aug_transforms,
    resnet18,
    vision_learner,
)


def train_from_manifest(manifest_path: Path, out_dir: Path, epochs: int) -> None:
    df = pd.read_csv(manifest_path)
    df = df[(df["is_valid"].astype(str) == "True") & (df["split"].isin(["train", "valid"]))].copy()
    df["is_valid_split"] = df["split"] == "valid"

    dblock = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_x=ColReader("path"),
        get_y=ColReader("genre"),
        splitter=ColSplitter("is_valid_split"),
        item_tfms=Resize(224),
        batch_tfms=aug_transforms(),
    )
    dls = dblock.dataloaders(df, bs=64)
    learn = vision_learner(
        dls,
        resnet18,
        metrics=[accuracy, F1Score(average="macro"), Precision(average="macro"), Recall(average="macro")],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    learn.path = out_dir
    learn.fine_tune(
        epochs,
        cbs=[
            SaveModelCallback(fname="best_resnet18"),
            EarlyStoppingCallback(monitor="valid_loss", patience=3),
        ],
    )
    learn.export(out_dir / "album_cover_genre_resnet18.pkl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FastAI album-cover genre classifier.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", default=Path("models"), type=Path)
    parser.add_argument("--epochs", default=5, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_from_manifest(args.manifest, args.out_dir, args.epochs)


if __name__ == "__main__":
    main()
