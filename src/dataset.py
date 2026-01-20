import json
import os

import numpy as np
import pandas as pd
from scipy import sparse

from src import config


def _infer_label_column(df):
    for name in ("ml_target", "target", "label"):
        if name in df.columns:
            return name
    return df.columns[-1]


def _load_edges(path):
    df = pd.read_csv(path)
    if df.shape[1] < 2:
        raise ValueError("Edges file must contain at least two columns.")
    cols = list(df.columns[:2])
    edges = df[cols].copy()
    edges.columns = ["src", "dst"]
    return edges


def _load_targets(path):
    df = pd.read_csv(path)
    if "id" not in df.columns:
        df = df.rename(columns={df.columns[0]: "id"})
    label_col = _infer_label_column(df)
    targets = df[["id", label_col]].copy()
    targets.columns = ["id", "label"]
    return targets


def _load_features_json(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    rows = []
    cols = []
    for node_id, feats in raw.items():
        if feats is None:
            continue
        node_id_int = int(node_id)
        for feat in feats:
            rows.append(node_id_int)
            cols.append(int(feat))
    if not rows:
        return sparse.csr_matrix((0, 0))
    n_nodes = max(rows) + 1
    n_feats = max(cols) + 1
    data = np.ones(len(rows), dtype=np.float32)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(n_nodes, n_feats))
    return mat


def _load_features_csv(path):
    df = pd.read_csv(path)
    if "node" not in df.columns:
        df = df.rename(columns={df.columns[0]: "node"})
    if "feature" not in df.columns:
        df = df.rename(columns={df.columns[1]: "feature"})

    rows = df["node"].astype(int).to_numpy()
    cols = df["feature"].astype(int).to_numpy()
    if rows.size == 0:
        return sparse.csr_matrix((0, 0))

    n_nodes = int(rows.max()) + 1
    n_feats = int(cols.max()) + 1
    data = np.ones(len(rows), dtype=np.float32)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(n_nodes, n_feats))
    return mat


def _ensure_rows(mat, total_rows):
    if mat.shape[0] >= total_rows:
        return mat
    extra = sparse.csr_matrix((total_rows - mat.shape[0], mat.shape[1]))
    return sparse.vstack([mat, extra])


def load_dataset(raw_dir):
    edges_path = os.path.join(raw_dir, config.RAW_EDGES_FILE)
    targets_path = os.path.join(raw_dir, config.RAW_TARGETS_FILE)
    features_path = os.path.join(raw_dir, config.RAW_FEATURES_FILE)

    if not os.path.exists(edges_path):
        raise FileNotFoundError(edges_path)
    if not os.path.exists(targets_path):
        raise FileNotFoundError(targets_path)

    edges_df = _load_edges(edges_path)
    targets_df = _load_targets(targets_path)

    features = None
    if os.path.exists(features_path):
        if features_path.endswith(".json"):
            features = _load_features_json(features_path)
        elif features_path.endswith(".csv"):
            features = _load_features_csv(features_path)
        else:
            features = _load_features_csv(features_path)
    else:
        alt_csv = os.path.join(raw_dir, "musae_git_features.csv")
        alt_json = os.path.join(raw_dir, "musae_git_features.json")
        if os.path.exists(alt_csv):
            features = _load_features_csv(alt_csv)
        elif os.path.exists(alt_json):
            features = _load_features_json(alt_json)

    id_set = set(edges_df["src"]).union(edges_df["dst"]).union(targets_df["id"])
    if features is not None:
        id_set.update(range(features.shape[0]))

    node_ids = sorted(id_set)
    id_map = {node_id: idx for idx, node_id in enumerate(node_ids)}

    edges = np.vstack(
        [
            edges_df["src"].map(id_map).astype(int).to_numpy(),
            edges_df["dst"].map(id_map).astype(int).to_numpy(),
        ]
    ).T

    labels = np.full(len(node_ids), -1, dtype=int)
    mapped_target_ids = targets_df["id"].map(id_map).astype(int).to_numpy()
    labels[mapped_target_ids] = targets_df["label"].astype(int).to_numpy()

    if features is not None:
        features = _ensure_rows(features, max(node_ids) + 1)
        features = features[node_ids]

    return {
        "edges": edges,
        "labels": labels,
        "features": features,
        "node_ids": node_ids,
        "id_map": id_map,
    }
