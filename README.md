# Image Tampering Detection (CASIA 2.0)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue)](requirements.txt)
[![Stars](https://img.shields.io/github/stars/ioanniskarvelis/Image-Tampering-Detection?logo=github)](https://github.com/ioanniskarvelis/Image-Tampering-Detection/stargazers)
[![Issues](https://img.shields.io/github/issues/ioanniskarvelis/Image-Tampering-Detection)](https://github.com/ioanniskarvelis/Image-Tampering-Detection/issues)
[![Last Commit](https://img.shields.io/github/last-commit/ioanniskarvelis/Image-Tampering-Detection)](https://github.com/ioanniskarvelis/Image-Tampering-Detection/commits/main)

End-to-end pipeline for detecting tampered images using classical ML (on hand-crafted features) and deep learning models (Custom CNN, MobileNetV2, ResNet50) on the CASIA 2.0 dataset.

## Structure
- `image_tampering.ipynb` – full workflow
- `results/` – plots, features (`*.npz`), models, and evaluation reports
- `casia_tide_v2/` – extracted dataset (ignored by git)

## Setup
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Data
- Download dataset zip file from https://drive.google.com/file/d/1IDUgcoUeonBxx2rASX-_QwV9fhbtqdY8/view
- Place `CASIA2.0_revised.zip` in the root or ensure `casia_tide_v2/CASIA2.0_revised/` exists.

## Run
- Open and run `image_tampering.ipynb` top-to-bottom. Artifacts are saved in `results/`.
- Or run the lightweight script (classical ML pipeline):

```bash
python run_pipeline.py --base-path ./casia_tide_v2/CASIA2.0_revised
# Optional for faster demo
python run_pipeline.py --base-path ./casia_tide_v2/CASIA2.0_revised --max-train 500
```

## Pipeline
- **Data preparation**: Build dataset inventory from `Au/` (authentic) and `Tp/` (tampered), save `results/dataset_inventory.csv`, and plot class distribution to `results/plots/class_distribution.png`.
- **Stratified splits**: Create train/val/test splits (defaults: test 0.15, val 0.15 of remaining) and save to `results/{train,val,test}_split.csv`.
- **Feature engineering (classical ML)**:
  - Channel statistics (mean, std, var, median, min, max, quartiles) on RGB
  - Grayscale statistics and HSV channel stats
  - Color histograms on RGB and HSV
  - Texture via Local Binary Patterns (LBP)
  - Edge/gradient features (Sobel magnitude, Canny density, Laplacian stats)
- **Modeling (classical ML)**: Scale features (`StandardScaler`) and train SVM, RandomForest, LogisticRegression, and KNN. Persist the fitted `Pipeline`s and scaler under `results/models/`.
- **Deep learning (optional, via notebook)**: Train/evaluate CustomCNN, MobileNetV2, and ResNet50 variants inside `image_tampering.ipynb`; save best/final weights and training histories under `results/models/` and `results/`.
- **Evaluation & artifacts**: Write per-model classification reports and ROC-AUC to `results/evaluation/`, confusion matrices to `results/plots/confusion_matrices.png`, and a classical ML summary CSV.

### Data layout
Place the dataset under `--base-path` with the following structure:

```bash
CASIA2.0_revised/
  Au/  # authentic images
  Tp/  # tampered images
```

Accepted image extensions: `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`.

### Command-line flags

| Flag | Default | Description |
| --- | --- | --- |
| `--base-path` | `./casia_tide_v2/CASIA2.0_revised` | Root containing `Au/` and `Tp/`. |
| `--max-train` | `None` | Optional cap on training images per class (for quick demos). |
| `--test-size` | `0.15` | Fraction for test split. |
| `--val-size` | `0.15` | Fraction for validation split (of remaining after test). |

### Feature set (151 dims)
- RGB channel stats: 3 channels × 8 stats = 24
- Grayscale stats: 4
- HSV channel stats: 3 channels × 2 stats = 6
- Color histograms: RGB (3×16) + HSV (3×16) = 96
- LBP histogram (uniform, P=8, R=1): 10
- Edge/gradient features: 6
- Noise residual features: 5

Total = 24 + 4 + 6 + 96 + 10 + 6 + 5 = 151

### Models and key hyperparameters
- SVM (RBF kernel, `probability=True`, `random_state=42`)
- RandomForest (`n_estimators=200`, `n_jobs=-1`, `random_state=42`)
- LogisticRegression (`max_iter=1000`, `random_state=42`)
- KNN (`n_neighbors=5`)
- All wrapped in `sklearn.pipeline.Pipeline` with `StandardScaler`.

### Generated artifacts
- Inventory and splits: `results/dataset_inventory.csv`, `results/{train,val,test}_split.csv`
- Features/scaler: `results/models/feature_scaler.pkl`
- Trained classical models: `results/models/{SVM,RandomForest,LogisticRegression,KNN}_classical.pkl`
- Evaluation reports: `results/evaluation/{Model}_classification_report.txt`
- Classical ML summary: `results/evaluation/classical_ml_results_summary.csv`
- Plots: `results/plots/class_distribution.png`, `results/plots/confusion_matrices.png`
- Deep learning (from notebook): best/final weights and histories under `results/models/` and `results/`

### Reproducibility
- Seeds fixed to `42` for Python `random` and NumPy; `StandardScaler` used prior to modeling.

## Results (from `results/evaluation/final_evaluation_report.txt`)
- Best model: CustomCNN — Accuracy 0.8296, Precision 0.7620, Recall 0.8464, F1 0.8020, ROC-AUC 0.8926
- Best classical ML: SVM — Accuracy 0.7452

## Notes
- Large datasets and heavy artifacts are excluded via `.gitignore`.
- Consider clearing notebook outputs before committing to keep diffs small.

## Preview
Some outputs generated by the notebook/script (saved under `results/plots/`):

![Class Distribution](results/plots/class_distribution.png)
![Training History - CustomCNN](results/plots/CustomCNN_training_history.png)
![Confusion Matrices](results/plots/confusion_matrices.png)

## License
MIT
