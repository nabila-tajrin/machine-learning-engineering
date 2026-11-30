"""Lab 04 — SVM on sklearn digits dataset."""
from __future__ import annotations

import matplotlib.pyplot as plt
from sklearn import datasets, svm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

digits = datasets.load_digits()
X = digits.images.reshape((len(digits.images), -1))
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)
print("Train shape:", X_train.shape, "| Test shape:", X_test.shape)

models = {
    "Model 1 (linear)": svm.SVC(kernel="linear"),
    "Model 2 (rbf)": svm.SVC(kernel="rbf"),
    "Model 3 (gamma=0.001)": svm.SVC(gamma=0.001),
    "Model 4 (gamma=0.001, C=0.1)": svm.SVC(gamma=0.001, C=0.1),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred) * 100
    print(f"Accuracy of {name}: {acc:.2f}%")

# Sample visualization
n = 30
plt.gray()
plt.matshow(digits.images[n])
plt.title(f"Digit sample index {n}, label={digits.target[n]}")
plt.savefig("digit_sample.png", dpi=120)
print("Saved digit_sample.png")
