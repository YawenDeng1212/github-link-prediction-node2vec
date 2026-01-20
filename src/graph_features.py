import json

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


def build_graph(edges, num_nodes, directed=False):
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(edges)
    return graph


def compute_graph_stats(graph):
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()
    avg_degree = (2 * num_edges) / max(1, num_nodes)
    density = nx.density(graph)

    if nx.is_directed(graph):
        components = nx.number_weakly_connected_components(graph)
        largest_cc = max(nx.weakly_connected_components(graph), key=len)
    else:
        components = nx.number_connected_components(graph)
        largest_cc = max(nx.connected_components(graph), key=len)

    stats = {
        "num_nodes": int(num_nodes),
        "num_edges": int(num_edges),
        "avg_degree": float(avg_degree),
        "density": float(density),
        "num_components": int(components),
        "largest_component_ratio": float(len(largest_cc) / max(1, num_nodes)),
    }
    return stats


def compute_structural_features(graph, num_nodes):
    degrees = np.array([graph.degree(n) for n in range(num_nodes)], dtype=np.float32)
    degree_norm = degrees / max(1.0, num_nodes - 1)
    clustering = nx.clustering(graph)
    clustering_arr = np.array(
        [clustering.get(n, 0.0) for n in range(num_nodes)], dtype=np.float32
    )
    pagerank = nx.pagerank(graph)
    pagerank_arr = np.array(
        [pagerank.get(n, 0.0) for n in range(num_nodes)], dtype=np.float32
    )
    return np.column_stack([degree_norm, clustering_arr, pagerank_arr])


def plot_degree_hist(graph, path):
    degrees = [d for _, d in graph.degree()]
    plt.figure(figsize=(8, 4))
    plt.hist(degrees, bins=50, color="#4c72b0", alpha=0.85)
    plt.title("Degree Distribution")
    plt.xlabel("Degree")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
