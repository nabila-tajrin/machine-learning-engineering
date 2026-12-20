# KNN on Wine dataset (with PCA)

From notebook `KNN_ML.ipynb`.

Pipeline:

1. Load **Wine** dataset (`sklearn.datasets.load_wine`)
2. **StandardScaler** on features
3. **PCA → 2 components** (for 2D decision regions)
4. Train/test split (80/20, `random_state=4`)
5. **KNeighborsClassifier** (`n_neighbors=5`, Minkowski distance)
6. Confusion matrix + train/test decision-region plots

Related: `lab_05-knn-iris/` (Iris KNN without this PCA workflow).

## Run

```bash
cd lab_06-knn-wine-pca
pip install -r requirements.txt
python knn_wine_pca.py --k 5
```

Plots and metrics are written under `outputs/`.
