"""Legacy MNIST loader (fetch_mldata is deprecated).
Prefer: from sklearn.datasets import fetch_openml
"""
from scipy.io import loadmat


def load_mnist(mnist_path="./mnist-original.mat"):
    mnist_raw = loadmat(mnist_path)
    return {
        "data": mnist_raw["data"].T,
        "target": mnist_raw["label"][0],
        "COL_NAMES": ["label", "data"],
        "DESCR": "mldata.org dataset: mnist-original",
    }
