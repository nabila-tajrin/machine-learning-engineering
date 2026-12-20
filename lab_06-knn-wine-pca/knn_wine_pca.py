"""
KNN on Wine dataset with StandardScaler + PCA(2) (from KNN_ML.ipynb).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn import datasets
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def plot_decision_regions(
    X: np.ndarray,
    y: np.ndarray,
    clf: KNeighborsClassifier,
    title: str,
    out_path: Path,
    step: float = 0.02,
) -> None:
    cmap = ListedColormap(("cyan", "pink", "green"))
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.arange(x1_min, x1_max, step),
        np.arange(x2_min, x2_max, step),
    )
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.contourf(xx, yy, Z, alpha=0.75, cmap=cmap)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    for i, label in enumerate(np.unique(y)):
        ax.scatter(
            X[y == label, 0],
            X[y == label, 1],
            color=cmap(i),
            label=str(label),
            edgecolors="black",
            s=40,
        )
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="KNN + PCA on Wine dataset")
    parser.add_argument("--k", type=int, default=5, help="Number of neighbors")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    wine = datasets.load_wine()
    X, y = wine.data, wine.target
    print(f"Wine samples={X.shape[0]}, features={X.shape[1]}, classes={len(np.unique(y))}")

    X_std = StandardScaler().fit_transform(X)
    X_pca = PCA(n_components=2, random_state=args.seed).fit_transform(X_std)
    print(f"PCA shape: {X_pca.shape}")

    x_train, x_test, y_train, y_test = train_test_split(
        X_pca, y, test_size=args.test_size, random_state=args.seed
    )

    clf = KNeighborsClassifier(n_neighbors=args.k, metric="minkowski")
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    print("Confusion matrix:\n", cm)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=wine.target_names))

    np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    (out / "metrics.txt").write_text(
        f"k={args.k}\naccuracy={acc:.6f}\nconfusion_matrix=\n{cm}\n"
    )

    plot_decision_regions(
        x_train, y_train, clf, "KNN - training", out / "knn_train_regions.png"
    )
    plot_decision_regions(
        x_test, y_test, clf, "KNN - testing", out / "knn_test_regions.png"
    )
    print("Done.")


if __name__ == "__main__":
    main()
