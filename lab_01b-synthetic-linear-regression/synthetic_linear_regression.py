"""
Exp-2 — Synthetic linear regression with online (per-sample) updates.
From exp2.ipynb: make_regression + iterative w, b updates + SE tracking.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_regression


def train_online(
    X: np.ndarray,
    t: np.ndarray,
    epochs: int,
    alpha: float,
    seed: int,
) -> tuple[float, float, list[float], np.ndarray]:
    rng = np.random.default_rng(seed)
    w = float(rng.random())
    b = float(rng.random())
    se_history: list[float] = []
    y = np.zeros_like(t, dtype=float)

    for epoch in range(epochs):
        se = 0.0
        for i in range(len(X)):
            y[i] = w * X[i] + b
            e = t[i] - y[i]
            w = w + alpha * e * X[i]
            b = b + alpha * e
            se += e * e
        se_history.append(se)
        print(f"epoch {epoch}: SE = {se:.6f}")

    return w, b, se_history, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic linear regression (online SGD)")
    parser.add_argument("--samples", type=int, default=100, help="M samples")
    parser.add_argument("--epochs", type=int, default=20, help="N epochs")
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=None, help="Learning rate (default: random in (0,1))")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    X, t = make_regression(
        n_samples=args.samples,
        n_features=1,
        noise=args.noise,
        random_state=args.seed,
    )
    X = X.reshape(args.samples)

    rng = np.random.default_rng(args.seed)
    alpha = float(args.alpha) if args.alpha is not None else float(rng.random())
    # keep alpha moderate if randomly chosen so training is stable
    if args.alpha is None:
        alpha = 0.01 + 0.05 * alpha

    print(f"M={args.samples}, epochs={args.epochs}, alpha={alpha:.4f}")
    w, b, se_history, y = train_online(X, t, args.epochs, alpha, args.seed)
    print(f"Final w={w:.6f}, b={b:.6f}")

    sample = float(rng.random())
    pred = sample * w + b
    print(f"Predict for unknown x={sample:.4f}: y={pred:.4f}")

    # Scatter data + fitted line
    order = np.argsort(X)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].scatter(X, t, s=18, alpha=0.7, label="targets t")
    axes[0].plot(X[order], (w * X + b)[order], color="crimson", label=f"fit y=wx+b")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("t / y")
    axes[0].set_title("Data and fitted line")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(args.epochs), se_history, marker="o", markersize=3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sum of squared errors (SE)")
    axes[1].set_title("SE vs epoch")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    path = out / "fit_and_se.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
