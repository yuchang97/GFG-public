"""Graph-partition based mini-batching for GFG.

Produces fixed mini-batches where each batch is a connected patch of the kNN
graph, so the sub-adjacency matrix is dense in edges (graph losses get real
signal) and no per-step sparse slicing is required.
"""
import numpy as np
import scipy.sparse as sp
import torch


def bfs_partition(adj_csr, batch_size, seed=0):
    """Partition cell indices into batches of ~batch_size via BFS over the graph.

    Each cell appears in exactly one batch. Disconnected / small components and
    leftovers are padded with random unassigned cells so every batch hits the
    target size, except possibly the very last one.
    """
    N = adj_csr.shape[0]
    rng = np.random.RandomState(seed)
    order = rng.permutation(N)
    assigned = np.zeros(N, dtype=bool)
    batches = []

    indptr = adj_csr.indptr
    indices = adj_csr.indices

    cursor = 0
    while cursor < N:
        while cursor < N and assigned[order[cursor]]:
            cursor += 1
        if cursor >= N:
            break

        seed_cell = int(order[cursor])
        batch = []
        queue = [seed_cell]
        seen = {seed_cell}
        head = 0
        while head < len(queue) and len(batch) < batch_size:
            cur = queue[head]
            head += 1
            if assigned[cur]:
                continue
            batch.append(cur)
            assigned[cur] = True
            for n in indices[indptr[cur]:indptr[cur + 1]]:
                n = int(n)
                if not assigned[n] and n not in seen:
                    queue.append(n)
                    seen.add(n)

        # Pad with unassigned cells if BFS exhausted the component
        if len(batch) < batch_size:
            need = batch_size - len(batch)
            ck = cursor
            while ck < N and need > 0:
                cand = int(order[ck])
                if not assigned[cand]:
                    batch.append(cand)
                    assigned[cand] = True
                    need -= 1
                ck += 1

        batches.append(np.array(batch, dtype=np.int64))

    return batches


def build_adjacency_matrices(adj_csr, batches, dtype=torch.float32):
    """For each batch, return a dense (B,B) torch tensor of the sub-adjacency."""
    mats = []
    for idx in batches:
        sub = adj_csr[idx][:, idx]
        if sp.issparse(sub):
            sub = sub.toarray()
        mats.append(torch.tensor(np.asarray(sub), dtype=dtype))
    return mats


def measure_density(adj_csr, batches):
    """Report edge density (nnz / B^2) statistics across batches."""
    densities = []
    for idx in batches:
        sub = adj_csr[idx][:, idx]
        nnz = sub.nnz if sp.issparse(sub) else int((sub != 0).sum())
        densities.append(nnz / (len(idx) ** 2))
    arr = np.array(densities)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "empty_frac": float((arr == 0).mean()),
    }
