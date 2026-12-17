# Exp-2 — Synthetic Linear Regression (online updates)

Generate 1D regression data with `sklearn.datasets.make_regression`, then fit

```text
y = w·x + b
```

with **online gradient steps** (one sample at a time):

```text
e = t − y
w ← w + α · e · x
b ← b + α · e
```

From notebook `exp2.ipynb`.

Related: `01-linear-regression/` / `lab_01-linear-regression/` (other linear-regression labs).

## Run

```bash
cd lab_01b-synthetic-linear-regression
pip install -r requirements.txt
python synthetic_linear_regression.py --epochs 20 --samples 100
```

Plots saved under `outputs/`.
