# LCA 01 — Handwritten vs Printed Text Classification (SVM)

**Task:** Classify image text as **handwritten** or **printed** using HOG features + SVM.  
**Author:** Nabila Tajrin Bristy (PGD AI&ML, MIT WPU)

---

## Pipeline

1. Load images from `data/train/{handwritten,printed}` and `data/test/{handwritten,printed}`
2. Resize to 180×180, normalize
3. Extract **HOG** features (`skimage.feature.hog`)
4. Scale features (`StandardScaler`)
5. Train **SVC** (linear baseline + optional GridSearch)
6. Report accuracy, classification report, confusion matrix

---

## Dataset layout (required)

Place your images like this (same structure as the Colab assignment):

```text
data/
├── train/
│   ├── handwritten/   # .png / .jpg
│   └── printed/
└── test/
    ├── handwritten/
    └── printed/
```

If `data/` is empty, the script generates a **small synthetic demo dataset** so the code still runs end-to-end.

---

## Folder structure

```text
lca-01-handwritten-vs-printed-svm/
├── README.md
├── requirements.txt
├── data/                 # put your images here
│   ├── train/
│   └── test/
└── classify_text_type_svm.py
```

---

## Run

```bash
cd lca-01-handwritten-vs-printed-svm
pip install -r requirements.txt
python classify_text_type_svm.py
```

Optional full hyperparameter search (slower):

```bash
python classify_text_type_svm.py --grid-search
```

---

## Notes

- Original Colab notebook used Google Drive paths and mixed in broken TF/`best_svm.evaluate` cells — those are removed.
- Core method matches the lab: **HOG + sklearn SVM**.
