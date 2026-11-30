"""
LCA 01 — Handwritten vs Printed text classification using HOG + SVM

Expects:
  data/train/handwritten, data/train/printed
  data/test/handwritten,  data/test/printed

If those folders have no images, a synthetic demo set is generated.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
IMG_SIZE = (180, 180)


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


def read_image_folder(folder: Path, img_size=IMG_SIZE) -> np.ndarray:
    images = []
    for path in list_images(folder):
        try:
            img = Image.open(path).convert("RGB").resize(img_size)
            images.append(np.asarray(img))
        except Exception as e:
            print(f"Skip {path}: {e}")
    if not images:
        return np.empty((0, img_size[1], img_size[0], 3), dtype=np.float32)
    return np.array(images, dtype=np.float32) / 255.0


def make_synthetic_word(text: str, handwritten: bool, size=IMG_SIZE) -> np.ndarray:
    """Simple synthetic printed vs 'handwritten-like' (noisy/offset) text image."""
    img = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 28 if not handwritten else 26)
    except Exception:
        font = ImageFont.load_default()
    x, y = 20, size[1] // 2 - 15
    if handwritten:
        x += np.random.randint(-5, 6)
        y += np.random.randint(-8, 9)
    draw.text((x, y), text, fill=(0, 0, 0), font=font)
    arr = np.asarray(img).astype(np.float32)
    if handwritten:
        noise = np.random.normal(0, 12, arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255)
    return arr / 255.0


def ensure_dataset() -> None:
    """If user data is missing, write a tiny synthetic train/test set."""
    needed = [
        DATA / "train" / "handwritten",
        DATA / "train" / "printed",
        DATA / "test" / "handwritten",
        DATA / "test" / "printed",
    ]
    for d in needed:
        d.mkdir(parents=True, exist_ok=True)

    counts = [len(list_images(d)) for d in needed]
    if sum(counts) > 0:
        return

    print("No images found under data/ — generating synthetic demo dataset...")
    words = ["hello", "world", "python", "machine", "learning", "vision", "text", "image"]
    for i, w in enumerate(words):
        for split, n in (("train", 8), ("test", 3)):
            for j in range(n):
                hw = make_synthetic_word(w, handwritten=True)
                pr = make_synthetic_word(w, handwritten=False)
                Image.fromarray((hw * 255).astype(np.uint8)).save(
                    DATA / split / "handwritten" / f"{w}_{j}.png"
                )
                Image.fromarray((pr * 255).astype(np.uint8)).save(
                    DATA / split / "printed" / f"{w}_{j}.png"
                )


def extract_hog_features(images: np.ndarray) -> np.ndarray:
    feats = []
    for image in images:
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        f, _ = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=True,
            transform_sqrt=True,
        )
        feats.append(f)
    return np.array(feats)


def shuffle_xy(X, y, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def main(grid_search: bool = False) -> None:
    ensure_dataset()

    X_hw_tr = read_image_folder(DATA / "train" / "handwritten")
    X_pr_tr = read_image_folder(DATA / "train" / "printed")
    X_hw_te = read_image_folder(DATA / "test" / "handwritten")
    X_pr_te = read_image_folder(DATA / "test" / "printed")

    print("Train handwritten:", len(X_hw_tr), "| printed:", len(X_pr_tr))
    print("Test  handwritten:", len(X_hw_te), "| printed:", len(X_pr_te))

    if len(X_hw_tr) == 0 or len(X_pr_tr) == 0:
        raise SystemExit("Need at least one train image per class under data/train/.")

    X_train = np.concatenate([X_hw_tr, X_pr_tr], axis=0)
    y_train = np.concatenate([np.zeros(len(X_hw_tr)), np.ones(len(X_pr_tr))])
    X_test = np.concatenate([X_hw_te, X_pr_te], axis=0) if len(X_hw_te) + len(X_pr_te) else X_train[:4].copy()
    y_test = (
        np.concatenate([np.zeros(len(X_hw_te)), np.ones(len(X_pr_te))])
        if len(X_hw_te) + len(X_pr_te)
        else y_train[:4].copy()
    )

    X_train, y_train = shuffle_xy(X_train, y_train)
    X_test, y_test = shuffle_xy(X_test, y_test)

    # Sample visualization
    n_show = min(6, len(X_train))
    plt.figure(figsize=(10, 4))
    for i in range(n_show):
        plt.subplot(1, n_show, i + 1)
        plt.imshow(X_train[i])
        plt.title("HW" if y_train[i] == 0 else "PR")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(ROOT / "samples.png", dpi=120)
    print("Saved samples.png")

    print("Extracting HOG features...")
    X_train_hog = extract_hog_features(X_train)
    X_test_hog = extract_hog_features(X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_hog)
    X_test_scaled = scaler.transform(X_test_hog)

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_scaled, y_train_enc, test_size=0.1, random_state=42
    )

    svm_clf = SVC(kernel="linear", probability=True, random_state=42)
    print("Training linear SVM...")
    svm_clf.fit(X_tr, y_tr)

    y_val_pred = svm_clf.predict(X_val)
    y_test_pred = svm_clf.predict(X_test_scaled)
    print(f"Validation accuracy: {accuracy_score(y_val, y_val_pred):.4f}")
    print(f"Test accuracy:       {accuracy_score(y_test_enc, y_test_pred):.4f}")
    names = ["handwritten", "printed"]
    print("\nTest classification report:")
    print(classification_report(y_test_enc, y_test_pred, target_names=names))
    print("Confusion matrix:\n", confusion_matrix(y_test_enc, y_test_pred))

    cv_scores = cross_val_score(svm_clf, X_train_scaled, y_train_enc, cv=min(5, len(X_train_scaled)))
    print("CV scores:", cv_scores, "| mean:", float(np.mean(cv_scores)))

    if grid_search:
        print("\nRunning GridSearchCV (may take a while)...")
        param_grid = {
            "C": [0.1, 1, 10],
            "gamma": ["scale", "auto"],
            "kernel": ["linear", "rbf"],
        }
        grid = GridSearchCV(
            SVC(probability=True, random_state=42),
            param_grid,
            cv=min(3, len(X_train_scaled)),
            n_jobs=-1,
            scoring="accuracy",
        )
        grid.fit(X_train_scaled, y_train_enc)
        print("Best params:", grid.best_params_)
        best = grid.best_estimator_
        y_best = best.predict(X_test_scaled)
        print(f"Best SVM test accuracy: {accuracy_score(y_test_enc, y_best):.4f}")
        print(classification_report(y_test_enc, y_best, target_names=names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-search", action="store_true")
    args = parser.parse_args()
    main(grid_search=args.grid_search)
