import csv
import math

import numpy as np
import networkx as nx
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def load_edges_csv(path):
    data = np.loadtxt(path, delimiter=",", dtype=int, skiprows=1)
    if data.ndim == 1 and data.size:
        data = data.reshape(1, -1)
    return data


def clean_edges(edges):
    mask = edges[:, 0] != edges[:, 1]
    edges = edges[mask]
    u = np.minimum(edges[:, 0], edges[:, 1])
    v = np.maximum(edges[:, 0], edges[:, 1])
    edges = np.column_stack([u, v])
    edges = np.unique(edges, axis=0)
    return edges


def build_graph(edges, num_nodes):
    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(edges)
    return graph


def _edge_set(edges):
    return {tuple(edge) for edge in edges}


def split_edges(edges, num_nodes, val_ratio, test_ratio, seed):
    graph = build_graph(edges, num_nodes)
    tree_edges = list(nx.minimum_spanning_edges(graph, data=False))
    tree_edges = np.array(tree_edges, dtype=int)

    tree_set = _edge_set(tree_edges)
    remaining = [edge for edge in edges if tuple(edge) not in tree_set]

    rng = np.random.default_rng(seed)
    rng.shuffle(remaining)

    num_edges = len(edges)
    num_val = int(num_edges * val_ratio)
    num_test = int(num_edges * test_ratio)

    val_edges = np.array(remaining[:num_val], dtype=int)
    test_edges = np.array(remaining[num_val : num_val + num_test], dtype=int)
    train_extra = np.array(remaining[num_val + num_test :], dtype=int)

    train_edges = np.vstack([tree_edges, train_extra]) if train_extra.size else tree_edges
    return train_edges, val_edges, test_edges


def sample_negative_edges(num_nodes, existing_edges, num_samples, seed):
    rng = np.random.default_rng(seed)
    negatives = set()
    existing = set(existing_edges)

    while len(negatives) < num_samples:
        batch_size = max(1024, num_samples - len(negatives))
        u = rng.integers(0, num_nodes, size=batch_size)
        v = rng.integers(0, num_nodes, size=batch_size)
        mask = u != v
        u = u[mask]
        v = v[mask]
        for uu, vv in zip(u, v):
            a = int(min(uu, vv))
            b = int(max(uu, vv))
            if (a, b) in existing or (a, b) in negatives:
                continue
            negatives.add((a, b))
            if len(negatives) >= num_samples:
                break

    return np.array(list(negatives), dtype=int)


def save_edges_csv(edges, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["src", "dst"])
        writer.writerows(edges.tolist())


def _neighbors(graph, num_nodes):
    return [set(graph.neighbors(n)) for n in range(num_nodes)]


def heuristic_scores(graph, edges):
    num_nodes = graph.number_of_nodes()
    neighbors = _neighbors(graph, num_nodes)
    degrees = np.array([len(neighbors[n]) for n in range(num_nodes)], dtype=np.float32)

    def common_neighbors(u, v):
        return len(neighbors[u].intersection(neighbors[v]))

    def jaccard(u, v):
        inter = neighbors[u].intersection(neighbors[v])
        union = neighbors[u].union(neighbors[v])
        return len(inter) / max(1, len(union))

    def adamic_adar(u, v):
        inter = neighbors[u].intersection(neighbors[v])
        score = 0.0
        for w in inter:
            deg = degrees[w]
            if deg > 1:
                score += 1.0 / math.log(deg)
        return score

    def preferential_attachment(u, v):
        return degrees[u] * degrees[v]

    scores = {
        "common_neighbors": [],
        "jaccard": [],
        "adamic_adar": [],
        "preferential_attachment": [],
    }

    for u, v in edges:
        scores["common_neighbors"].append(common_neighbors(u, v))
        scores["jaccard"].append(jaccard(u, v))
        scores["adamic_adar"].append(adamic_adar(u, v))
        scores["preferential_attachment"].append(preferential_attachment(u, v))

    for key in scores:
        scores[key] = np.array(scores[key], dtype=np.float32)
    return scores


def evaluate_scores(pos_scores, neg_scores):
    y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_scores = np.concatenate([pos_scores, neg_scores])

    metrics = {}
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_scores))
    except ValueError:
        metrics["roc_auc"] = 0.5
    metrics["pr_auc"] = float(average_precision_score(y_true, y_scores))

    preds = (y_scores >= 0.5).astype(int)
    metrics["f1"] = float(f1_score(y_true, preds))
    return metrics
