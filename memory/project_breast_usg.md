---
name: Breast USG Segmentation Thesis Repo
description: Undergraduate thesis project — Modified U-Net for breast ultrasound lesion segmentation. Repo structure created April 2026.
type: project
---

U-Net lesion segmentation thesis converted to structured academic repo at `D:\Code\notebooks\`.

**Why:** User's undergraduate thesis (skripsi), wants it as an academic reference repo on GitHub.

**How to apply:** When assisting with this project, refer to the structured repo layout below and the thesis topic.

## Thesis
Title: "Implementasi Model U-Net Termodifikasi untuk Segmentasi Lesi pada Citra Ultrasound Payudara"
(Modified U-Net for Breast Ultrasound Lesion Segmentation)

## Models
- U-Net (Ronneberger 2015)
- U-Net++ (2 variants: with/without BatchNorm)
- UResNet = U-Net + ResNet50 backbone (2 variants: with/without BatchNorm)
- U-Net with Non-Local Means denoising preprocessing

## Datasets
- BrEaST (252 images) — Method 2 training, mask keyword='tumor'
- BUSI (644 images)   — Method 1 training, mask keyword='mask'
- BUID (97 images)    — test set for both methods, mask keyword='Mask'

## Repo Structure
```
D:\Code\notebooks\
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── data_loader.py   # load_data, load_dataset, kfold_split
│   ├── models.py        # build_unet, build_unet_plus, build_unet_resnet50
│   ├── metrics.py       # evaluate_model_to_dataframe, extract_lesion_features
│   └── visualization.py # plot_predictions, plot_correlation_heatmap, etc.
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_model_architecture.ipynb
│   ├── 03_training.ipynb
│   ├── 04_evaluation.ipynb
│   └── 05_feature_analysis.ipynb
├── results/             # CSV outputs
├── assets/              # Figures
└── (original scratch .ipynb files in root)
```

## Key Results (Test set BUID)
Best Method 1: UResNet V2 — JSI 78.54%, DSC 86.89%
Best Method 2: UResNet V1 — JSI 80.72%, DSC 88.70%

## Feature Analysis
15 features: morphological (area, circularity, solidity, elongation, extent, eccentricity),
intensity (contrast, CNR, edge sharpness), texture/GLCM (contrast, energy, correlation, homogeneity, ASM, dissimilarity).
Pearson correlation with JSI/DSC.
