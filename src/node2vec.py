import numpy as np
from gensim.models import Word2Vec


def _node2vec_step(rng, neighbors, neighbor_sets, prev_node, curr_node, p, q):
    nbrs = neighbors[curr_node]
    if not nbrs:
        return None

    if prev_node is None:
        return int(rng.choice(nbrs))

    weights = np.empty(len(nbrs), dtype=np.float32)
    prev_neighbors = neighbor_sets[prev_node]
    for idx, dst in enumerate(nbrs):
        if dst == prev_node:
            weights[idx] = 1.0 / p
        elif dst in prev_neighbors:
            weights[idx] = 1.0
        else:
            weights[idx] = 1.0 / q

    probs = weights / weights.sum()
    return int(rng.choice(nbrs, p=probs))


def generate_walks(graph, num_walks, walk_length, p, q, seed):
    rng = np.random.default_rng(seed)
    num_nodes = graph.number_of_nodes()
    neighbors = [list(graph.neighbors(n)) for n in range(num_nodes)]
    neighbor_sets = [set(nbrs) for nbrs in neighbors]

    walks = []
    nodes = np.arange(num_nodes)
    for _ in range(num_walks):
        rng.shuffle(nodes)
        for start in nodes:
            walk = [int(start)]
            prev_node = None
            curr_node = int(start)
            for _ in range(walk_length - 1):
                next_node = _node2vec_step(
                    rng, neighbors, neighbor_sets, prev_node, curr_node, p, q
                )
                if next_node is None:
                    break
                walk.append(next_node)
                prev_node, curr_node = curr_node, next_node
            walks.append([str(n) for n in walk])
    return walks


def train_embeddings(
    walks,
    dimensions,
    window_size,
    epochs,
    workers,
    seed,
):
    model = Word2Vec(
        sentences=walks,
        vector_size=dimensions,
        window=window_size,
        min_count=0,
        sg=1,
        workers=workers,
        epochs=epochs,
        seed=seed,
    )
    return model


def embeddings_matrix(model, num_nodes):
    dim = model.vector_size
    mat = np.zeros((num_nodes, dim), dtype=np.float32)
    for node in range(num_nodes):
        key = str(node)
        if key in model.wv:
            mat[node] = model.wv[key]
    return mat


def edge_embeddings(embeddings, edges, method):
    u = embeddings[edges[:, 0]]
    v = embeddings[edges[:, 1]]
    if method == "hadamard":
        return u * v
    if method == "concat":
        return np.hstack([u, v])
    if method == "l1":
        return np.abs(u - v)
    if method == "l2":
        diff = u - v
        return diff * diff
    raise ValueError(f"Unknown edge embedding method: {method}")
