import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.dataset import load_dataset
from src.link_prediction import (
    build_graph,
    clean_edges,
    load_edges_csv,
    sample_negative_edges,
    save_edges_csv,
    split_edges,
)
from src.node2vec import edge_embeddings, embeddings_matrix, generate_walks, train_embeddings


def parse_list(raw, cast=float):
    if raw is None:
        return []
    return [cast(item.strip()) for item in raw.split(",") if item.strip()]


def parse_pairs(raw):
    pairs = []
    if not raw:
        return pairs
    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = item.split(",")
        if len(parts) != 2:
            raise ValueError(f"Invalid p,q pair: {item}")
        pairs.append((float(parts[0]), float(parts[1])))
    return pairs


def parse_args():
    parser = argparse.ArgumentParser(description="Run node2vec ablation grid.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--split-dir", default="splits")
    parser.add_argument("--seed-list", default="42")
    parser.add_argument("--dims", default="32,64,128")
    parser.add_argument("--pqs", default="1,4;1,0.25")
    parser.add_argument("--edge-methods", default="hadamard,concat")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--walk-length", type=int, default=40)
    parser.add_argument("--num-walks", type=int, default=5)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--regenerate-splits", action="store_true")
    return parser.parse_args()


def _split_paths(split_dir):
    return {
        "train_pos": os.path.join(split_dir, "train_pos.csv"),
        "val_pos": os.path.join(split_dir, "val_pos.csv"),
        "test_pos": os.path.join(split_dir, "test_pos.csv"),
        "train_neg": os.path.join(split_dir, "train_neg.csv"),
        "val_neg": os.path.join(split_dir, "val_neg.csv"),
        "test_neg": os.path.join(split_dir, "test_neg.csv"),
    }


def load_or_create_splits(edges, num_nodes, args):
    paths = _split_paths(args.split_dir)
    need_split = args.regenerate_splits or not all(
        os.path.exists(path) for path in paths.values()
    )

    if not need_split:
        return {
            "train_pos": load_edges_csv(paths["train_pos"]),
            "val_pos": load_edges_csv(paths["val_pos"]),
            "test_pos": load_edges_csv(paths["test_pos"]),
            "train_neg": load_edges_csv(paths["train_neg"]),
            "val_neg": load_edges_csv(paths["val_neg"]),
            "test_neg": load_edges_csv(paths["test_neg"]),
        }

    os.makedirs(args.split_dir, exist_ok=True)
    train_pos, val_pos, test_pos = split_edges(
        edges, num_nodes, args.val_ratio, args.test_ratio, int(args.seed_list.split(",")[0])
    )

    all_edge_set = {tuple(edge) for edge in edges}
    train_neg = sample_negative_edges(
        num_nodes, all_edge_set, len(train_pos), int(args.seed_list.split(",")[0])
    )
    val_neg = sample_negative_edges(
        num_nodes, all_edge_set, len(val_pos), int(args.seed_list.split(",")[0]) + 1
    )
    test_neg = sample_negative_edges(
        num_nodes, all_edge_set, len(test_pos), int(args.seed_list.split(",")[0]) + 2
    )

    save_edges_csv(train_pos, paths["train_pos"])
    save_edges_csv(val_pos, paths["val_pos"])
    save_edges_csv(test_pos, paths["test_pos"])
    save_edges_csv(train_neg, paths["train_neg"])
    save_edges_csv(val_neg, paths["val_neg"])
    save_edges_csv(test_neg, paths["test_neg"])

    return {
        "train_pos": train_pos,
        "val_pos": val_pos,
        "test_pos": test_pos,
        "train_neg": train_neg,
        "val_neg": val_neg,
        "test_neg": test_neg,
    }


def build_edge_dataset(embeddings, pos_edges, neg_edges, method):
    X_pos = edge_embeddings(embeddings, pos_edges, method)
    X_neg = edge_embeddings(embeddings, neg_edges, method)
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(len(pos_edges)), np.zeros(len(neg_edges))])
    return X, y


def evaluate_probabilities(y_true, y_score):
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
    }


def main():
    args = parse_args()
    os.makedirs(args.report_dir, exist_ok=True)

    seed_list = [int(s) for s in parse_list(args.seed_list, int)]
    dims_list = [int(d) for d in parse_list(args.dims, int)]
    pq_pairs = parse_pairs(args.pqs)
    edge_methods = [m.strip() for m in args.edge_methods.split(",") if m.strip()]

    data = load_dataset(args.raw_dir)
    edges = clean_edges(data["edges"])
    num_nodes = len(data["node_ids"])

    splits = load_or_create_splits(edges, num_nodes, args)
    train_graph = build_graph(splits["train_pos"], num_nodes)

    rows = []
    for seed in seed_list:
        for dims in dims_list:
            for p, q in pq_pairs:
                for method in edge_methods:
                    walks = generate_walks(
                        train_graph,
                        num_walks=args.num_walks,
                        walk_length=args.walk_length,
                        p=p,
                        q=q,
                        seed=seed,
                    )

                    model = train_embeddings(
                        walks,
                        dimensions=dims,
                        window_size=args.window_size,
                        epochs=args.epochs,
                        workers=args.workers,
                        seed=seed,
                    )

                    embeddings = embeddings_matrix(model, num_nodes)
                    X_train, y_train = build_edge_dataset(
                        embeddings, splits["train_pos"], splits["train_neg"], method
                    )
                    X_val, y_val = build_edge_dataset(
                        embeddings, splits["val_pos"], splits["val_neg"], method
                    )
                    X_test, y_test = build_edge_dataset(
                        embeddings, splits["test_pos"], splits["test_neg"], method
                    )

                    scaler = StandardScaler()
                    X_train = scaler.fit_transform(X_train)
                    X_val = scaler.transform(X_val)
                    X_test = scaler.transform(X_test)

                    clf = LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        solver="lbfgs",
                    )
                    clf.fit(X_train, y_train)

                    val_scores = clf.predict_proba(X_val)[:, 1]
                    test_scores = clf.predict_proba(X_test)[:, 1]

                    val_metrics = evaluate_probabilities(y_val, val_scores)
                    test_metrics = evaluate_probabilities(y_test, test_scores)

                    rows.append(
                        {
                            "seed": seed,
                            "dimensions": dims,
                            "p": p,
                            "q": q,
                            "edge_method": method,
                            "val_roc_auc": val_metrics["roc_auc"],
                            "val_pr_auc": val_metrics["pr_auc"],
                            "test_roc_auc": test_metrics["roc_auc"],
                            "test_pr_auc": test_metrics["pr_auc"],
                        }
                    )

    raw_path = os.path.join(args.report_dir, "ablation_raw.csv")
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["dimensions", "p", "q", "edge_method"])
        .agg(
            val_roc_auc_mean=("val_roc_auc", "mean"),
            val_roc_auc_std=("val_roc_auc", "std"),
            val_pr_auc_mean=("val_pr_auc", "mean"),
            val_pr_auc_std=("val_pr_auc", "std"),
            test_roc_auc_mean=("test_roc_auc", "mean"),
            test_roc_auc_std=("test_roc_auc", "std"),
            test_pr_auc_mean=("test_pr_auc", "mean"),
            test_pr_auc_std=("test_pr_auc", "std"),
        )
        .reset_index()
    )
    summary.to_csv(os.path.join(args.report_dir, "ablation_summary.csv"), index=False)


if __name__ == "__main__":
    main()
