"""1D linear regression without sklearn (closed form)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

data_path = Path(__file__).parent / "data-1d.csv"
X, Y = [], []
for line in open(data_path):
    x, y = line.strip().split(",")
    X.append(float(x))
    Y.append(float(y))
X = np.array(X)
Y = np.array(Y)

denominator = X.dot(X) - X.mean() * X.sum()
a = (X.dot(Y) - Y.mean() * X.sum()) / denominator
b = (Y.mean() * X.dot(X) - X.mean() * X.dot(Y)) / denominator
Yhat = a * X + b

plt.scatter(X, Y)
plt.plot(X, Yhat)
plt.title(f"y = {a:.3f}x + {b:.3f}")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "fit.png", dpi=120)
plt.close()

r2 = 1 - (Y - Yhat).dot(Y - Yhat) / (Y - Y.mean()).dot(Y - Y.mean())
print("a =", a, "b =", b)
print("r-squared =", r2)
