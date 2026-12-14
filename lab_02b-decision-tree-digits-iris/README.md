# Lab — Decision Trees on Digits & Iris (MLlab2)

From `MLlab2.ipynb`:

1. **Handwritten digits** (`sklearn.datasets.load_digits`) — `DecisionTreeClassifier` with **entropy**, train / val / test split, tree plot, misclassification %
2. **Iris** (`load_iris`) — default decision tree, `plot_tree`, test misclassification %

## Run

```bash
cd lab_02b-decision-tree-digits-iris
pip install -r requirements.txt
python decision_tree_digits_iris.py
```

Plots are saved under `outputs/`.

## Related folders

- `02-decision-trees-ensemble` / `lab_02-decision-trees-ensemble` — Iris trees / ensembles (other lab)
- `07-svm-handwritten-digits` / `lab_04-…` — digits with **SVM**, not trees
