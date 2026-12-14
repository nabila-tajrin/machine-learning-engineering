"""
MLlab2 — Decision trees on digits and Iris datasets.

Part A: load_digits → entropy DecisionTree → train/val/test errors
Part B: load_iris → DecisionTree → test error + tree plot
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, tree
from sklearn.model_selection import train_test_split

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def misclassification_count(preds, y) -> int:
    return int(np.sum(np.asarray(preds) != np.asarray(y)))


def misclassification_pct(preds, y) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    return misclassification_count(preds, y) * (100.0 / n)


def part_digits() -> None:
    print("\n=== Part A: Digits + DecisionTree (entropy) ===")
    digits = datasets.load_digits()
    X = digits.data
    Y = digits.target
    n = len(Y)
    print(f"Samples: {n}, features: {X.shape[1]}, classes: {digits.target_names}")

    # Lab-style 70% train / 15% val / 15% test via random permutation
    rng = np.random.default_rng(42)
    indices = rng.permutation(n)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    x_train, y_train = X[train_idx], Y[train_idx]
    x_val, y_val = X[val_idx], Y[val_idx]
    x_test, y_test = X[test_idx], Y[test_idx]
    print(f"Split sizes — train: {len(y_train)}, val: {len(y_val)}, test: {len(y_test)}")

    model = tree.DecisionTreeClassifier(criterion="entropy", max_depth=15, random_state=42)
    model.fit(x_train, y_train)

    # Visualize (can be large; save to file)
    fig, ax = plt.subplots(figsize=(14, 10))
    tree.plot_tree(
        model,
        filled=True,
        fontsize=6,
        feature_names=digits.feature_names,
        ax=ax,
        max_depth=4,  # readable preview; full tree is deep
    )
    ax.set_title("Digits decision tree (entropy, plot max_depth=4)")
    fig.tight_layout()
    path = OUT / "digits_tree_preview.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved {path}")

    val_preds = model.predict(x_val)
    test_preds = model.predict(x_test)
    val_err = misclassification_count(val_preds, y_val)
    test_err = misclassification_count(test_preds, y_test)
    print(f"Validation misclassifications: {val_err} ({misclassification_pct(val_preds, y_val):.2f}%)")
    print(f"Test misclassifications: {test_err} ({misclassification_pct(test_preds, y_test):.2f}%)")


def part_iris() -> None:
    print("\n=== Part B: Iris + DecisionTree ===")
    iris = datasets.load_iris()
    X, Y = iris.data, iris.target
    x_train, x_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.3, random_state=3
    )
    print(f"Train: {len(y_train)}, test: {len(y_test)}")

    clf = tree.DecisionTreeClassifier(random_state=42)
    clf.fit(x_train, y_train)

    fig, ax = plt.subplots(figsize=(12, 10))
    tree.plot_tree(
        clf,
        feature_names=iris.feature_names,
        class_names=list(iris.target_names),
        filled=True,
        ax=ax,
    )
    ax.set_title("Iris decision tree")
    fig.tight_layout()
    path = OUT / "iris_tree.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved {path}")

    test_preds = clf.predict(x_test)
    errs = misclassification_count(test_preds, y_test)
    pct = misclassification_pct(test_preds, y_test)
    print(f"Test misclassifications: {errs} ({pct:.2f}%)")
    print("Predictions:", test_preds)
    print("True labels:", y_test)


def main() -> None:
    part_digits()
    part_iris()
    print("\nDone.")


if __name__ == "__main__":
    main()
