"""Univariate GD linear regression on Advertising (Radio -> Sales)."""
from pathlib import Path
import pandas as pd

data = pd.read_csv(Path(__file__).parent / "advertising.csv")
radio = data["Radio"].values
sales = data["Sales"].values


def cost_function(x, y, w, b):
    n = len(x)
    return sum((y[i] - (w * x[i] + b)) ** 2 for i in range(n)) / n

def update_weights(x, y, w, b, lr):
    n = len(x)
    dw = sum(-2 * x[i] * (y[i] - (w * x[i] + b)) for i in range(n)) / n
    db = sum(-2 * (y[i] - (w * x[i] + b)) for i in range(n)) / n
    return w - dw * lr, b - db * lr


def train(x, y, w=0.0, b=0.0, lr=0.0001, iters=1000):
    history = []
    for i in range(iters):
        w, b = update_weights(x, y, w, b, lr)
        c = cost_function(x, y, w, b)
        history.append(c)
        if i % 100 == 0:
            print(f"iter={i:4d}  weight={w:.4f}  bias={b:.4f}  cost={c:.4f}")
    return w, b, history


if __name__ == "__main__":
    w, b, hist = train(radio, sales)
    print(f"Final: weight={w:.4f}, bias={b:.4f}, cost={hist[-1]:.4f}")
