import os
import glob
import argparse
import random
import warnings
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
import joblib

warnings.filterwarnings('ignore')

# -------------------------
# Configuration and Helpers
# -------------------------
DEFAULT_BASE_PATH = './casia_tide_v2/CASIA2.0_revised'
IMG_SIZE = (256, 256)
RANDOM_STATE = 42

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def ensure_dirs():
    dirs = [
        'results',
        'results/models',
        'results/plots',
        'results/features',
        'results/evaluation',
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def get_image_files(directory):
    exts = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff']
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(directory, ext)))
    return files


def load_image(image_path, target_size=None):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if target_size:
        img = cv2.resize(img, target_size)
    return img


def extract_statistical_features(image: np.ndarray) -> np.ndarray:
    features = []
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    for channel in range(3):
        ch = image[:, :, channel]
        features.extend([
            np.mean(ch),
            np.std(ch),
            np.var(ch),
            np.median(ch),
            np.min(ch),
            np.max(ch),
            np.percentile(ch, 25),
            np.percentile(ch, 75),
        ])

    features.extend([
        np.mean(gray), np.std(gray), np.var(gray), np.median(gray)
    ])

    for channel in range(3):
        ch = hsv[:, :, channel]
        features.extend([np.mean(ch), np.std(ch)])

    return np.array(features, dtype=np.float32)


def extract_color_histogram_features(image: np.ndarray, bins: int = 16) -> np.ndarray:
    features = []
    for channel in range(3):
        hist = cv2.calcHist([image], [channel], None, [bins], [0, 256])
        features.extend(hist.flatten())
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    for channel in range(3):
        hist = cv2.calcHist([hsv], [channel], None, [bins], [0, 256])
        features.extend(hist.flatten())
    return np.array(features, dtype=np.float32)


def extract_lbp_features(image: np.ndarray, radius: int = 1, n_points: int = 8) -> np.ndarray:
    from skimage.feature import local_binary_pattern
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
    hist = hist.astype(np.float32)
    hist /= (hist.sum() + 1e-7)
    return hist


def extract_edge_features(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    canny = cv2.Canny(gray, 50, 150)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    feats = [
        float(np.mean(sobel_mag)),
        float(np.std(sobel_mag)),
        float(np.sum(canny > 0) / (canny.shape[0] * canny.shape[1])),
        float(np.mean(lap)),
        float(np.std(lap)),
        float(np.var(lap)),
    ]
    return np.array(feats, dtype=np.float32)


def extract_noise_features(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    noise = gray.astype(np.float32) - blur.astype(np.float32)
    median_filtered = cv2.medianBlur(gray, 5)
    median_noise = gray.astype(np.float32) - median_filtered.astype(np.float32)
    feats = [
        float(np.std(noise)),
        float(np.mean(np.abs(noise))),
        float(np.var(noise)),
        float(np.std(median_noise)),
        float(np.mean(np.abs(median_noise))),
    ]
    return np.array(feats, dtype=np.float32)


def extract_all_features(image_path: str) -> np.ndarray:
    image = load_image(image_path, target_size=IMG_SIZE)
    if image is None:
        return None
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    feats = []
    feats.append(extract_statistical_features(image))
    feats.append(extract_color_histogram_features(image, bins=16))
    feats.append(extract_lbp_features(image))
    feats.append(extract_edge_features(image))
    feats.append(extract_noise_features(image))
    return np.concatenate(feats, axis=0).astype(np.float32)


def build_inventory(base_path: str) -> pd.DataFrame:
    au_path = os.path.join(base_path, 'Au')
    tp_path = os.path.join(base_path, 'Tp')
    au_files = get_image_files(au_path)
    tp_files = get_image_files(tp_path)

    data = []
    for fp in au_files:
        data.append({'file_path': fp, 'filename': os.path.basename(fp), 'label': 0, 'class': 'authentic'})
    for fp in tp_files:
        data.append({'file_path': fp, 'filename': os.path.basename(fp), 'label': 1, 'class': 'tampered'})

    df = pd.DataFrame(data)
    return df


def create_splits(df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15, random_state: int = RANDOM_STATE):
    train_val_df, test_df = train_test_split(df, test_size=test_size, stratify=df['label'], random_state=random_state)
    val_size_adjusted = val_size / (1 - test_size)
    train_df, val_df = train_test_split(train_val_df, test_size=val_size_adjusted, stratify=train_val_df['label'], random_state=random_state)
    return train_df, val_df, test_df


def train_classical_models(X_train, y_train, X_val, y_val):
    models = {
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }

    results = {}
    for name, model in models.items():
        clf = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])
        clf.fit(X_train, y_train)
        y_val_pred = clf.predict(X_val)
        y_val_proba = None
        try:
            if hasattr(clf.named_steps['model'], 'predict_proba'):
                y_val_proba = clf.predict_proba(X_val)[:, 1]
        except Exception:
            y_val_proba = None

        report = classification_report(y_val, y_val_pred, target_names=['Authentic', 'Tampered'], digits=4)
        roc = None
        if y_val_proba is not None:
            try:
                roc = roc_auc_score(y_val, y_val_proba)
            except Exception:
                roc = None

        results[name] = {
            'pipeline': clf,
            'report': report,
            'roc_auc': roc,
            'cm': confusion_matrix(y_val, y_val_pred)
        }
    return results


def plot_class_distribution(df: pd.DataFrame, out_path: str):
    plt.figure(figsize=(6, 4))
    df['class'].value_counts().plot(kind='bar', color=['skyblue', 'lightcoral'])
    plt.title('Class Distribution')
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrices(results: dict, out_path: str):
    import math
    n = len(results)
    cols = 2
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 6 * rows))
    axes = np.array(axes).reshape(rows, cols)

    idx = 0
    for name, res in results.items():
        r = idx // cols
        c = idx % cols
        ax = axes[r, c]
        cm = res['cm']
        ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(f'{name} Confusion Matrix')
        tick_marks = np.arange(2)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(['Authentic', 'Tampered'])
        ax.set_yticklabels(['Authentic', 'Tampered'])
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        ax.set_ylabel('True label')
        ax.set_xlabel('Predicted label')
        idx += 1

    while idx < rows * cols:
        r = idx // cols
        c = idx % cols
        axes[r, c].axis('off')
        idx += 1

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Lightweight CASIA 2.0 image tampering pipeline (classical ML).')
    parser.add_argument('--base-path', type=str, default=DEFAULT_BASE_PATH, help='Base dataset path with Au/ and Tp/')
    parser.add_argument('--max-train', type=int, default=None, help='Optional cap on training images per class')
    parser.add_argument('--test-size', type=float, default=0.15)
    parser.add_argument('--val-size', type=float, default=0.15)
    args = parser.parse_args()

    ensure_dirs()

    if not os.path.exists(args.base_path):
        raise SystemExit(f"Base path not found: {args.base_path}")

    df = build_inventory(args.base_path)
    if df.empty:
        raise SystemExit('No images found under Au/ and Tp/.')

    if args.max_train is not None:
        df_auth = df[df['class'] == 'authentic'].sample(min(args.max_train, sum(df['class'] == 'authentic')), random_state=RANDOM_STATE)
        df_tamp = df[df['class'] == 'tampered'].sample(min(args.max_train, sum(df['class'] == 'tampered')), random_state=RANDOM_STATE)
        df = pd.concat([df_auth, df_tamp], ignore_index=True).sample(frac=1.0, random_state=RANDOM_STATE)

    df.to_csv('results/dataset_inventory.csv', index=False)
    plot_class_distribution(df, 'results/plots/class_distribution.png')

    train_df, val_df, test_df = create_splits(df, test_size=args.test_size, val_size=args.val_size)
    train_df.to_csv('results/train_split.csv', index=False)
    val_df.to_csv('results/val_split.csv', index=False)
    test_df.to_csv('results/test_split.csv', index=False)

    def extract_for_df(df_part: pd.DataFrame):
        X_list, y_list = [], []
        for _, row in df_part.iterrows():
            feats = extract_all_features(row['file_path'])
            if feats is not None:
                X_list.append(feats)
                y_list.append(row['label'])
        return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)

    print('Extracting features for training set...')
    X_train, y_train = extract_for_df(train_df)

    print('Extracting features for validation set...')
    X_val, y_val = extract_for_df(val_df)

    scaler = StandardScaler().fit(X_train)
    joblib.dump(scaler, 'results/models/feature_scaler.pkl')
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    print('Training classical models...')
    results = train_classical_models(X_train_scaled, y_train, X_val_scaled, y_val)

    summary_rows = []
    for name, res in results.items():
        with open(os.path.join('results', 'evaluation', f'{name}_classification_report.txt'), 'w', encoding='utf-8') as f:
            f.write(res['report'])
            if res['roc_auc'] is not None:
                f.write(f"\nROC-AUC: {res['roc_auc']:.4f}\n")

        joblib.dump(res['pipeline'], os.path.join('results', 'models', f'{name}_classical.pkl'))

        summary_rows.append({
            'Model': name,
            'ROC_AUC': res['roc_auc'] if res['roc_auc'] is not None else np.nan
        })

    plot_confusion_matrices(results, 'results/plots/confusion_matrices.png')

    pd.DataFrame(summary_rows).to_csv(os.path.join('results', 'evaluation', 'classical_ml_results_summary.csv'), index=False)
    print('Pipeline completed. Outputs saved under results/.')


if __name__ == '__main__':
    main()
