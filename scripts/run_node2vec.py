import argparse
import csv
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.dataset import load_dataset
from src.link_prediction import (
    clean_edges,
    load_edges_csv,
    sample_negative_edges,
    save_edges_csv,
    split_edges,
)
from src.node2vec import edge_embeddings, embeddings_matrix, generate_walks, train_embeddings
from src.link_prediction import build_graph


def parse_args():
    parser = argparse.ArgumentParser(description="Run node2vec + LR for link prediction.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--split-dir", default="splits")
    parser.add_argument("--tag", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--q", type=float, default=1.0)
    parser.add_argument("--dimensions", type=int, default=64)
    parser.add_argument("--walk-length", type=int, default=40)
    parser.add_argument("--num-walks", type=int, default=5)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--edge-method",
        choices=["hadamard", "concat", "l1", "l2"],
        default="hadamard",
    )
    parser.add_argument("--embeddings-out", default="")
    parser.add_argument("--reuse-embeddings", default="")
    parser.add_argument("--append-csv", default="reports/node2vec_runs.csv")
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
        edges, num_nodes, args.val_ratio, args.test_ratio, args.seed
    )

    all_edge_set = {tuple(edge) for edge in edges}
    train_neg = sample_negative_edges(
        num_nodes, all_edge_set, len(train_pos), args.seed
    )
    val_neg = sample_negative_edges(num_nodes, all_edge_set, len(val_pos), args.seed + 1)
    test_neg = sample_negative_edges(
        num_nodes, all_edge_set, len(test_pos), args.seed + 2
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

    data = load_dataset(args.raw_dir)
    edges = clean_edges(data["edges"])
    num_nodes = len(data["node_ids"])

    splits = load_or_create_splits(edges, num_nodes, args)
    if args.reuse_embeddings:
        embeddings = np.load(args.reuse_embeddings)
        if embeddings.shape[0] != num_nodes:
            raise ValueError("Embeddings rows do not match node count.")
        dims = int(embeddings.shape[1])
    else:
        train_graph = build_graph(splits["train_pos"], num_nodes)
        walks = generate_walks(
            train_graph,
            num_walks=args.num_walks,
            walk_length=args.walk_length,
            p=args.p,
            q=args.q,
            seed=args.seed,
        )

        model = train_embeddings(
            walks,
            dimensions=args.dimensions,
            window_size=args.window_size,
            epochs=args.epochs,
            workers=args.workers,
            seed=args.seed,
        )

        embeddings = embeddings_matrix(model, num_nodes)
        dims = args.dimensions

        if args.embeddings_out:
            np.save(args.embeddings_out, embeddings)
    X_train, y_train = build_edge_dataset(
        embeddings, splits["train_pos"], splits["train_neg"], args.edge_method
    )
    X_val, y_val = build_edge_dataset(
        embeddings, splits["val_pos"], splits["val_neg"], args.edge_method
    )
    X_test, y_test = build_edge_dataset(
        embeddings, splits["test_pos"], splits["test_neg"], args.edge_method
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

    output = {
        "config": {
            "p": args.p,
            "q": args.q,
            "dimensions": dims,
            "walk_length": args.walk_length,
            "num_walks": args.num_walks,
            "window_size": args.window_size,
            "epochs": args.epochs,
            "edge_method": args.edge_method,
            "seed": args.seed,
            "tag": args.tag,
            "reuse_embeddings": args.reuse_embeddings,
            "embeddings_out": args.embeddings_out,
        },
        "metrics": {
            "val": evaluate_probabilities(y_val, val_scores),
            "test": evaluate_probabilities(y_test, test_scores),
        },
    }

    suffix = f"_{args.tag}" if args.tag else ""
    out_path = os.path.join(args.report_dir, f"node2vec_metrics{suffix}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, sort_keys=True)

    if args.append_csv:
        row = {
            "tag": args.tag,
            "dimensions": dims,
            "p": args.p,
            "q": args.q,
            "walk_length": args.walk_length,
            "num_walks": args.num_walks,
            "window_size": args.window_size,
            "epochs": args.epochs,
            "edge_method": args.edge_method,
            "seed": args.seed,
            "val_roc_auc": output["metrics"]["val"]["roc_auc"],
            "val_pr_auc": output["metrics"]["val"]["pr_auc"],
            "test_roc_auc": output["metrics"]["test"]["roc_auc"],
            "test_pr_auc": output["metrics"]["test"]["pr_auc"],
            "metrics_path": out_path,
            "reuse_embeddings": args.reuse_embeddings,
            "embeddings_out": args.embeddings_out,
        }
        os.makedirs(os.path.dirname(args.append_csv), exist_ok=True)
        write_header = not os.path.exists(args.append_csv)
        with open(args.append_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
