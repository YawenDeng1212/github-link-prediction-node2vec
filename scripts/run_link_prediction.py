import argparse
import os
import sys

import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.dataset import load_dataset
from src.graph_features import compute_structural_features
from src.link_prediction import (
    build_graph,
    clean_edges,
    evaluate_scores,
    heuristic_scores,
    sample_negative_edges,
    save_edges_csv,
    split_edges,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run link prediction pipeline.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--split-dir", default="splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    return parser.parse_args()


def edge_features_structural(struct_features, edges):
    u = edges[:, 0]
    v = edges[:, 1]
    fu = struct_features[u]
    fv = struct_features[v]
    return np.hstack([fu, fv, np.abs(fu - fv), fu * fv])


def build_edge_dataset(pos_edges, neg_edges, features):
    X_pos = edge_features_structural(features, pos_edges)
    X_neg = edge_features_structural(features, neg_edges)
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(len(pos_edges)), np.zeros(len(neg_edges))])
    return X, y


def evaluate_probabilities(y_true, y_score):
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
    }
    return metrics


def main():
    args = parse_args()
    os.makedirs(args.report_dir, exist_ok=True)
    os.makedirs(args.split_dir, exist_ok=True)

    data = load_dataset(args.raw_dir)
    edges = clean_edges(data["edges"])
    num_nodes = len(data["node_ids"])

    train_pos, val_pos, test_pos = split_edges(
        edges, num_nodes, args.val_ratio, args.test_ratio, args.seed
    )

    all_edge_set = {tuple(edge) for edge in edges}
    train_neg = sample_negative_edges(
        num_nodes, all_edge_set, len(train_pos), args.seed
    )
    val_neg = sample_negative_edges(
        num_nodes, all_edge_set, len(val_pos), args.seed + 1
    )
    test_neg = sample_negative_edges(
        num_nodes, all_edge_set, len(test_pos), args.seed + 2
    )

    save_edges_csv(train_pos, os.path.join(args.split_dir, "train_pos.csv"))
    save_edges_csv(val_pos, os.path.join(args.split_dir, "val_pos.csv"))
    save_edges_csv(test_pos, os.path.join(args.split_dir, "test_pos.csv"))
    save_edges_csv(train_neg, os.path.join(args.split_dir, "train_neg.csv"))
    save_edges_csv(val_neg, os.path.join(args.split_dir, "val_neg.csv"))
    save_edges_csv(test_neg, os.path.join(args.split_dir, "test_neg.csv"))

    train_graph = build_graph(train_pos, num_nodes)

    baseline = {"val": {}, "test": {}}
    val_scores = heuristic_scores(train_graph, val_pos)
    val_neg_scores = heuristic_scores(train_graph, val_neg)
    for key in val_scores:
        baseline["val"][key] = evaluate_scores(val_scores[key], val_neg_scores[key])

    test_scores = heuristic_scores(train_graph, test_pos)
    test_neg_scores = heuristic_scores(train_graph, test_neg)
    for key in test_scores:
        baseline["test"][key] = evaluate_scores(
            test_scores[key], test_neg_scores[key]
        )

    with open(os.path.join(args.report_dir, "linkpred_baselines.json"), "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2, sort_keys=True)

    struct_features = compute_structural_features(train_graph, num_nodes)
    X_train, y_train = build_edge_dataset(train_pos, train_neg, struct_features)
    X_val, y_val = build_edge_dataset(val_pos, val_neg, struct_features)
    X_test, y_test = build_edge_dataset(test_pos, test_neg, struct_features)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
    )
    model.fit(X_train, y_train)

    val_scores = model.predict_proba(X_val)[:, 1]
    test_scores = model.predict_proba(X_test)[:, 1]

    metrics = {
        "logreg_struct": {
            "val": evaluate_probabilities(y_val, val_scores),
            "test": evaluate_probabilities(y_test, test_scores),
        }
    }

    with open(os.path.join(args.report_dir, "linkpred_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
