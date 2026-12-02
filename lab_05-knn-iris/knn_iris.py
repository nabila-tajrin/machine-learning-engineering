"""
Lab 05 / Experiment 06 — K-Nearest Neighbors on Iris

Pipeline matches the lab notebook:
  load Iris → train/test split → StandardScaler → KNN(k=5)
  → confusion matrix + classification report
  → PCA 2D decision-boundary plot
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn import datasets
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def main() -> None:
    # ------------------------------------------------------------------
    # Load Iris
    # ------------------------------------------------------------------
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    class_names = iris.target_names

    print("Samples:", X.shape[0], "| features:", X.shape[1])
    print("Classes:", list(class_names))
    print("Feature names:", list(feature_names))

    # ------------------------------------------------------------------
    # Split
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0
    )
    print("\nTrain size:", X_train.shape[0], "| Test size:", X_test.shape[0])

    # ------------------------------------------------------------------
    # Standardize (fit on train only)
    # ------------------------------------------------------------------
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # ------------------------------------------------------------------
    # Train KNN
    # ------------------------------------------------------------------
    k = 5
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_s, y_train)
    print(f"\nTrained KNeighborsClassifier(n_neighbors={k})")

    # ------------------------------------------------------------------
    # Predict & evaluate
    # ------------------------------------------------------------------
    y_pred = knn.predict(X_test_s)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

    # ------------------------------------------------------------------
    # PCA → 2D decision boundaries (training set)
    # ------------------------------------------------------------------
    pca = PCA(n_components=2, random_state=0)
    X_train_2d = pca.fit_transform(X_train_s)

    knn_2d = KNeighborsClassifier(n_neighbors=k)
    knn_2d.fit(X_train_2d, y_train)

    x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
    y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.05),
        np.arange(y_min, y_max, 0.05),
    )
    Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    cmap_light = ListedColormap(["#FFAAAA", "#AAFFAA", "#AAAAFF"])
    cmap_bold = ListedColormap(["#FF0000", "#00AA00", "#0000FF"])

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.35, cmap=cmap_light)
    scatter = plt.scatter(
        X_train_2d[:, 0],
        X_train_2d[:, 1],
        c=y_train,
        cmap=cmap_bold,
        edgecolor="k",
        s=40,
    )
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title(f"KNN Decision Boundaries (Training Set, k={k})")
    plt.legend(
        handles=scatter.legend_elements()[0],
        labels=list(class_names),
        title="Class",
    )
    plt.tight_layout()
    out = "knn_decision_boundaries.png"
    plt.savefig(out, dpi=120)
    print(f"\nSaved plot -> {out}")
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    main()
