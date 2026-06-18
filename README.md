---
updated: 2026-06-18T19:02:31+02:00
---
# Album Cover Genre Classification

Yandex Practicum DS/CV project: predict music genre from album-cover images. The solution uses transfer learning on a pretrained **ResNet34** backbone with **fastai** and a stratified split dataset.

## Repository Structure

- [`notebooks/Masterskaya_YP_DS_CV_recommendation_2024-03_clean_root_colab_1.ipynb`](./notebooks/Masterskaya_YP_DS_CV_recommendation_2024-03_clean_root_colab_1.ipynb) - executed notebook with training logs, loss curves, confusion matrix, and results.
- [`notebooks/album_cover_genre_clean.ipynb`](./notebooks/album_cover_genre_clean.ipynb) - clean template notebook for local development.
- [`src/`](./src/) - utility python scripts for building dataset manifests, stratified splits, sample grids, and local training.
- [`requirements.txt`](./requirements.txt) - library dependencies.

## Dataset & Privacy Note

The dataset consists of **7,820 valid PNG images (300x300 pixels)** distributed across 10 music genres. 

Since this is a private dataset from the Yandex Practicum curriculum, the raw image assets are not redistributed in this repository. To run this project locally, you must provide your own images organized in subfolders by genre, or generate a dataset matching the structure below.

### Genre Class Counts

| Genre | PNG count |
|---|---:|
| anime | 1198 |
| black metal | 451 |
| classical | 955 |
| country | 1486 |
| disco | 468 |
| edm | 719 |
| jazz | 821 |
| pop | 813 |
| rap | 328 |
| reggae | 581 |

Total: 7,820 images.

## Model & Results

The classifier was trained using transfer learning on **ResNet34** with a stratified 80/20 train/validation split.

### Training Details
- **Batch Size**: 64
- **Image Size**: 224x224 (with `aug_transforms()` data augmentation)
- **Epochs**: fine-tuned for up to 10 epochs with `EarlyStoppingCallback` (patience=3) and `SaveModelCallback` on `valid_loss`.
- **Early Stopping**: Triggered at Epoch 4 (best model found at Epoch 1).

### Validation Metrics (Best Epoch 1)
- **Validation Loss**: `1.1584`
- **Accuracy**: **63.26%** (vs. **19.0%** majority-class baseline of `country`)
- **Macro F1**: **60.10%**
- **Macro Precision**: **61.31%**
- **Macro Recall**: **60.02%**

### Error Analysis & Confusion Pairs
The model achieves solid performance across most genres, but exhibits confusion between classes with shared visual themes (e.g. text styles, color palettes, or scenery):
1. **`pop` predicted as `country`** (33 cases)
2. **`jazz` predicted as `country`** (30 cases)
3. **`country` predicted as `pop`** (23 cases)
4. **`jazz` predicted as `classical`** (21 cases)
5. **`anime` predicted as `pop`** (18 cases)
6. **`reggae` predicted as `country`** (18 cases)

## Tech Stack
- Python, Jupyter / Google Colab
- fastai, PyTorch, torchvision
- scikit-learn (metrics)
- pandas, numpy, matplotlib, seaborn
