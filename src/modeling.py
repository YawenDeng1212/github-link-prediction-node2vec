import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def _evaluate(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro")),
    }


def train_logreg(X, labels, splits):
    model = LogisticRegression(
        max_iter=2000,
        solver="saga",
        n_jobs=-1,
    )
    train_idx = splits["train"]
    val_idx = splits["val"]
    test_idx = splits["test"]

    model.fit(X[train_idx], labels[train_idx])
    metrics = {
        "train": _evaluate(labels[train_idx], model.predict(X[train_idx])),
        "val": _evaluate(labels[val_idx], model.predict(X[val_idx])),
        "test": _evaluate(labels[test_idx], model.predict(X[test_idx])),
    }
    return model, metrics


def train_random_forest(X_dense, labels, splits, seed):
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    train_idx = splits["train"]
    val_idx = splits["val"]
    test_idx = splits["test"]

    model.fit(X_dense[train_idx], labels[train_idx])
    metrics = {
        "train": _evaluate(labels[train_idx], model.predict(X_dense[train_idx])),
        "val": _evaluate(labels[val_idx], model.predict(X_dense[val_idx])),
        "test": _evaluate(labels[test_idx], model.predict(X_dense[test_idx])),
    }
    return model, metrics


def plot_confusion_matrix(y_true, y_pred, path):
    disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    disp.figure_.tight_layout()
    disp.figure_.savefig(path, dpi=150)
    plt.close(disp.figure_)


def save_metrics(metrics, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
