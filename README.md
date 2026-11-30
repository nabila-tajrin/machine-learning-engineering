# Machine Learning Engineering

**Author:** [Nabila Tajrin](https://github.com/nabilatajrin)

## Folder prefixes

| Prefix | Meaning |
|--------|--------|
| `lab_` | Lab experiments (runnable Python) |
| `lca_` | LCA / assignment projects |
| `course_` | Course tracks (exercises / notes) — *pending rename of older folders* |

See [NAMING.md](NAMING.md).

## Labs

| Folder | Description |
|--------|-------------|
| [`lab_01-linear-regression`](lab_01-linear-regression/) | Linear regression (manual + sklearn) |
| [`lab_02-decision-trees-ensemble`](lab_02-decision-trees-ensemble/) | Decision trees & ensembles (Iris) |
| [`lab_03-titanic-naive-bayes`](lab_03-titanic-naive-bayes/) | Titanic + GaussianNB |
| [`lab_04-svm-handwritten-digits`](lab_04-svm-handwritten-digits/) | SVM digits |
| [`lca_01-handwritten-vs-printed-svm`](lca_01-handwritten-vs-printed-svm/) | HOG + SVM text type |

```bash
cd lab_01-linear-regression && pip install -r requirements.txt && python linear_regression.py
cd ../lab_04-svm-handwritten-digits && pip install -r requirements.txt && python svm_digits.py
cd ../lca_01-handwritten-vs-printed-svm && pip install -r requirements.txt && python classify_text_type_svm.py
```

Legacy unprefixed lab folders (`01-…`, `07-…`) may still exist temporarily; prefer the `lab_` / `lca_` paths.

## Course material (legacy names)

- `supervised-learning-with-scikit-learn`
- `Data Preprocessing for Machine Learning`
- `Exploratory Data Analysis in Python`
- `MLOps Fundamentals`
- `Understanding Data Engineering`
- `Understanding Machine Learning`
- `end-to-end-machine-learning`

These will use the `course_` prefix when renamed.

## License
MIT © Nabila Tajrin
