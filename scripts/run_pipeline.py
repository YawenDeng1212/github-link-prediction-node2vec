import argparse
import os
import sys

import numpy as np
from scipy import sparse

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.dataset import load_dataset
from src.graph_features import (
    build_graph,
    compute_graph_stats,
    compute_structural_features,
    plot_degree_hist,
    save_json,
)
from src.modeling import (
    plot_confusion_matrix,
    save_metrics,
    train_logreg,
    train_random_forest,
)
from src.splits import make_splits


def parse_args():
    parser = argparse.ArgumentParser(description="Run MUSAE GitHub ML pipeline.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--directed", action="store_true")
    parser.add_argument("--no-raw-features", action="store_true")
    parser.add_argument("--run-rf", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.report_dir, exist_ok=True)

    data = load_dataset(args.raw_dir)
    edges = data["edges"]
    labels = data["labels"]
    raw_features = data["features"]

    num_nodes = len(labels)
    labeled_mask = labels >= 0

    graph = build_graph(edges, num_nodes, directed=args.directed)
    stats = compute_graph_stats(graph)
    stats["labeled_nodes"] = int(labeled_mask.sum())
    stats["feature_dims"] = {
        "raw_features": int(raw_features.shape[1]) if raw_features is not None else 0,
        "struct_features": 3,
    }

    label_values, label_counts = np.unique(labels[labeled_mask], return_counts=True)
    stats["label_distribution"] = {
        str(int(label)): int(count)
        for label, count in zip(label_values, label_counts)
    }

    save_json(stats, os.path.join(args.report_dir, "eda.json"))
    plot_degree_hist(graph, os.path.join(args.report_dir, "degree_hist.png"))

    structural = compute_structural_features(graph, num_nodes)
    structural_sparse = sparse.csr_matrix(structural)

    use_raw = (raw_features is not None) and (not args.no_raw_features)
    if use_raw:
        X = sparse.hstack([raw_features, structural_sparse], format="csr")
    else:
        X = structural_sparse

    splits = make_splits(
        labels,
        labeled_mask,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed,
    )

    metrics = {}
    logreg_model, logreg_metrics = train_logreg(X, labels, splits)
    metrics["logreg"] = logreg_metrics

    test_idx = splits["test"]
    test_pred = logreg_model.predict(X[test_idx])
    plot_confusion_matrix(
        labels[test_idx],
        test_pred,
        os.path.join(args.report_dir, "confusion_matrix.png"),
    )

    if args.run_rf:
        _, rf_metrics = train_random_forest(structural, labels, splits, args.seed)
        metrics["random_forest_struct"] = rf_metrics

    save_metrics(metrics, os.path.join(args.report_dir, "metrics.json"))


if __name__ == "__main__":
    main()
