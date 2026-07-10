"""
RVGWL_library.py

Rising Visibility Graph (RVG) construction and Weisfeiler--Lehman (WL)
subtree-kernel utilities for labeled time-series experiments.

The intended workflow is:
    time series -> RVG -> WL kernel matrix -> distance matrix -> t-SNE

Graph representation
--------------------
Public functions use an adjacency-list representation:
    G[i] = list of vertex indices adjacent to vertex i

For an RVG, vertex i corresponds to the i-th observation in the time series.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, List, Sequence, Union

import numpy as np

AdjList = List[List[int]]
GraphLike = Union[Sequence[Iterable[int]], np.ndarray]


# ============================================================
# Graph helpers
# ============================================================

def normalize_adj_list(G: Sequence[Iterable[int]], *, undirected: bool = True) -> AdjList:
    """
    Validate and canonicalize an adjacency-list graph.

    Parameters
    ----------
    G:
        Adjacency-list graph. G[i] contains neighbors of vertex i.
    undirected:
        If True, symmetrize the graph.

    Returns
    -------
    list[list[int]]
        Sorted adjacency list with duplicates and self-loops removed.
    """
    n = len(G)
    adj_sets = [set() for _ in range(n)]

    for i, neigh in enumerate(G):
        for j in neigh:
            j = int(j)
            if j < 0 or j >= n:
                raise IndexError(f"neighbor index {j} of vertex {i} is out of range for n={n}.")
            if j == i:
                continue
            adj_sets[i].add(j)
            if undirected:
                adj_sets[j].add(i)

    return [sorted(s) for s in adj_sets]


def adj_matrix_to_list(A: np.ndarray, *, undirected: bool = True) -> AdjList:
    """Convert a square adjacency matrix to adjacency-list format."""
    A = np.asarray(A, dtype=bool)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square 2D adjacency matrix.")
    if undirected:
        A = A | A.T
    return [np.flatnonzero(A[i]).astype(int).tolist() for i in range(A.shape[0])]


def adj_list_to_matrix(G: Sequence[Iterable[int]], *, undirected: bool = True) -> np.ndarray:
    """Convert an adjacency-list graph to a boolean adjacency matrix."""
    G_norm = normalize_adj_list(G, undirected=undirected)
    n = len(G_norm)
    A = np.zeros((n, n), dtype=bool)
    for i, neigh in enumerate(G_norm):
        A[i, neigh] = True
    return A


def _as_adj_list(G: GraphLike, *, undirected: bool = True) -> AdjList:
    """Accept adjacency-list or adjacency-matrix input and return an adjacency list."""
    if isinstance(G, np.ndarray):
        return adj_matrix_to_list(G, undirected=undirected)
    return normalize_adj_list(G, undirected=undirected)


def reverse_adj_list(G: Sequence[Iterable[int]]) -> AdjList:
    """
    Reverse a directed adjacency-list graph.

    Original graph:
        G[i] contains outgoing neighbors j, meaning i -> j.

    Returned graph:
        G_rev[j] contains incoming neighbors i.
    """
    n = len(G)
    G_rev = [[] for _ in range(n)]

    for i, neigh in enumerate(G):
        for j in neigh:
            j = int(j)
            if j < 0 or j >= n:
                raise IndexError(f"neighbor index {j} of vertex {i} is out of range for n={n}.")
            if j == i:
                continue
            G_rev[j].append(i)

    return [sorted(set(neigh)) for neigh in G_rev]


# ============================================================
# Rising Visibility Graph (RVG)
# ============================================================

def is_rvg_edge_exist(
    data: Sequence[float],
    i: int,
    j: int,
    *,
    adjacent_always: bool = True,
) -> bool:
    """
    Decide whether an RVG edge exists between time indices i and j.

    RVG definition
    --------------
    Assume i < j and let x_t be the value of the time series at index t.

    Adjacent vertices:
        If adjacent_always=True, j = i + 1 is always connected.

    Non-adjacent vertices:
        An edge is created from i to j when both conditions hold:

        1. Rising condition:
               x_j > x_i

        2. Visibility condition:
               For every k such that i < k < j,

               x_k < x_i + (x_j - x_i) * (k - i) / (j - i)

           In words, every intermediate point must lie strictly below the
           straight line segment connecting (i, x_i) and (j, x_j).

    Parameters
    ----------
    data:
        One-dimensional numeric time series.
    i, j:
        Time indices. This function requires i < j.
    adjacent_always:
        If True, adjacent observations are connected regardless of the rising
        condition. This matches the common visibility-graph convention that
        neighboring time points are visible to each other.
    """
    if i >= j:
        raise ValueError("is_rvg_edge_exist requires i < j.")

    series = np.asarray(data, dtype=float)
    if series.ndim != 1:
        raise ValueError("data must be one-dimensional.")

    n = len(series)
    if i < 0 or j < 0 or i >= n or j >= n:
        raise IndexError("i or j is out of range.")

    segment = series[i : j + 1]
    if not np.isfinite(segment).all():
        return False

    if adjacent_always and j == i + 1:
        return True

    x_i = series[i]
    x_j = series[j]

    if x_j <= x_i:
        return False

    for k in range(i + 1, j):
        x_line = x_i + (x_j - x_i) * (k - i) / (j - i)
        if series[k] >= x_line:
            return False

    return True


def make_rvg(
    data: Sequence[float],
    time_window: int | None = None,
    *,
    directed: bool = False,
    adjacent_always: bool = True,
) -> AdjList:
    """
    Construct a Rising Visibility Graph from a one-dimensional time series.

    Parameters
    ----------
    data:
        One-dimensional numeric time series.
    time_window:
        Maximum index distance for edge creation. If None, all pairs are checked.
    directed:
        If False, the returned graph is undirected. If True, an edge is stored
        only from the earlier time index i to the later time index j.
    adjacent_always:
        Passed to is_rvg_edge_exist.

    Returns
    -------
    list[list[int]]
        RVG adjacency list.
    """
    series = np.asarray(data, dtype=float)
    if series.ndim != 1:
        raise ValueError("data must be one-dimensional.")

    n = len(series)
    if n == 0:
        return []

    if time_window is None:
        max_dist = n - 1
    else:
        max_dist = int(time_window)
        if max_dist < 1:
            raise ValueError("time_window must be >= 1.")

    G: AdjList = [[] for _ in range(n)]
    for i in range(n - 1):
        upper = min(n, i + max_dist + 1)
        for j in range(i + 1, upper):
            if is_rvg_edge_exist(series, i, j, adjacent_always=adjacent_always):
                G[i].append(j)
                if not directed:
                    G[j].append(i)

    return [sorted(neigh) for neigh in G]


# Backward-compatible aliases matching common naming in older scripts.
is_RVG_edge_exist = is_rvg_edge_exist
make_RVG = make_rvg


# ============================================================
# Weisfeiler--Lehman subtree kernel
# ============================================================

def _initial_labels(G: AdjList, label_type: str = "all 0") -> list[str]:
    """
    Create initial vertex labels for WL refinement.

    Supported label_type values:
    - "degree": initial label is the vertex degree.
    - "all 0": every vertex has the same label.
    - "index": initial label is the vertex index.
    """
    label_type = label_type.lower().strip()
    if label_type == "degree":
        return [str(len(neigh)) for neigh in G]
    if label_type in {"all 0", "all0", "constant", "same"}:
        return ["0" for _ in G]
    if label_type == "index":
        return [str(i) for i in range(len(G))]
    raise ValueError("Unsupported label_type. Use 'degree', 'all 0', or 'index'.")


def _counter_from_labels(labels: Sequence[str], iteration: int) -> Counter:
    """Count WL labels at one iteration."""
    return Counter((iteration, label) for label in labels)


def wl_subtree_features(
    graphs: Sequence[GraphLike],
    *,
    h: int = 2,
    include_initial_label: bool = True,
    label_type: str = "all 0",
    directed: bool = False,
    neighbor_mode: str = "out",
) -> list[Counter]:
    """
    Compute WL subtree feature counters for a collection of graphs.

    WL subtree-kernel definition
    ----------------------------
    Each vertex has a discrete label. At iteration l = 1, ..., h, the label of
    vertex v is updated by compressing the signature

        (current label of v, sorted multiset of labels of neighbors of v).

    The feature vector of a graph is the histogram of vertex labels over WL
    iterations. The WL subtree kernel between two graphs G and H is the inner
    product of these histograms:

        K_WL(G, H) = <phi_WL(G), phi_WL(H)>.

    This function performs label compression jointly across all graphs in the
    input collection at each iteration. This makes the resulting feature labels
    globally consistent across the kernel matrix.

    Parameters
    ----------
    graphs:
        Graphs in adjacency-list or adjacency-matrix format.
    h:
        Number of WL refinement iterations.
    include_initial_label:
        If True, include labels at iteration 0 in the feature histogram.
    label_type:
        Initial vertex labeling scheme. Use "degree" or "all 0" in ordinary
        unlabeled-graph experiments.
    directed:
        If False, graphs are symmetrized before WL refinement. If True,
        direction is preserved.
    neighbor_mode:
        Used only when directed=True.
        - "out": update with outgoing-neighbor labels.
        - "in": update with incoming-neighbor labels.

    Returns
    -------
    list[Counter]
        One sparse feature counter for each input graph.
    """
    if h < 0:
        raise ValueError("h must be >= 0.")
    if neighbor_mode not in {"out", "in"}:
        raise ValueError("neighbor_mode must be 'out' or 'in'.")

    prepared_graphs = [_as_adj_list(G, undirected=not directed) for G in graphs]
    if directed and neighbor_mode == "in":
        prepared_graphs = [reverse_adj_list(G) for G in prepared_graphs]

    labels = [_initial_labels(G, label_type=label_type) for G in prepared_graphs]
    features = [Counter() for _ in prepared_graphs]

    if include_initial_label:
        for idx, graph_labels in enumerate(labels):
            features[idx].update(_counter_from_labels(graph_labels, 0))

    for iteration in range(1, h + 1):
        all_signatures: list[tuple[str, tuple[str, ...]]] = []
        signatures_by_graph: list[list[tuple[str, tuple[str, ...]]]] = []

        for G, graph_labels in zip(prepared_graphs, labels):
            graph_signatures = []
            for v, neigh in enumerate(G):
                neigh_labels = tuple(sorted(graph_labels[u] for u in neigh))
                graph_signatures.append((graph_labels[v], neigh_labels))
            signatures_by_graph.append(graph_signatures)
            all_signatures.extend(graph_signatures)

        signature_to_label: dict[tuple[str, tuple[str, ...]], str] = {}
        for sig in all_signatures:
            if sig not in signature_to_label:
                signature_to_label[sig] = str(len(signature_to_label))

        labels = [
            [signature_to_label[sig] for sig in graph_signatures]
            for graph_signatures in signatures_by_graph
        ]

        for idx, graph_labels in enumerate(labels):
            features[idx].update(_counter_from_labels(graph_labels, iteration))

    return features


def _counter_dot(c1: Counter, c2: Counter) -> float:
    """Sparse dot product for Counter feature vectors."""
    if len(c1) > len(c2):
        c1, c2 = c2, c1
    return float(sum(v * c2.get(k, 0) for k, v in c1.items()))


def wl_kernel_matrix(
    graphs: Sequence[GraphLike],
    *,
    h: int = 2,
    include_initial_label: bool = True,
    label_type: str = "all 0",
    normalized: bool = True,
    directed: bool = False,
    neighbor_mode: str = "out",
) -> np.ndarray:
    """
    Compute a WL subtree-kernel matrix for a collection of graphs.

    If normalized=True, K[i, j] is divided by sqrt(K[i, i] * K[j, j]).
    """
    features = wl_subtree_features(
        graphs,
        h=h,
        include_initial_label=include_initial_label,
        label_type=label_type,
        directed=directed,
        neighbor_mode=neighbor_mode,
    )

    n = len(features)
    K = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i, n):
            value = _counter_dot(features[i], features[j])
            K[i, j] = value
            K[j, i] = value

    if normalized:
        diag = np.sqrt(np.maximum(np.diag(K), 0.0))
        denom = np.outer(diag, diag)
        K = np.divide(K, denom, out=np.zeros_like(K), where=denom > 0)
        K = np.clip(K, -1.0, 1.0)
        np.fill_diagonal(K, 1.0)

    return K


def wl_kernel(
    G1: GraphLike,
    G2: GraphLike,
    *,
    h: int = 2,
    include_initial_label: bool = True,
    label_type: str = "all 0",
    normalized: bool = True,
    directed: bool = False,
    neighbor_mode: str = "out",
) -> float:
    """Compute the WL subtree kernel between two graphs."""
    K = wl_kernel_matrix(
        [G1, G2],
        h=h,
        include_initial_label=include_initial_label,
        label_type=label_type,
        normalized=normalized,
        directed=directed,
        neighbor_mode=neighbor_mode,
    )
    return float(K[0, 1])


def kernel_to_distance(K: np.ndarray) -> np.ndarray:
    """
    Convert a kernel matrix to a Euclidean-style distance matrix.

    For feature vectors phi_i and phi_j,

        d(i, j)^2 = K(i, i) + K(j, j) - 2 K(i, j).

    When K is a normalized WL kernel, this is equivalent to the distance between
    normalized WL feature vectors.
    """
    K = np.asarray(K, dtype=float)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("K must be a square 2D matrix.")

    diag = np.diag(K)
    D2 = diag[:, None] + diag[None, :] - 2.0 * K
    D2 = np.maximum(D2, 0.0)
    D = np.sqrt(D2)
    np.fill_diagonal(D, 0.0)
    return D


def rvg_wl_kernel_matrix(
    series_list: Sequence[Sequence[float]],
    *,
    time_window: int | None = None,
    rvg_directed: bool = False,
    adjacent_always: bool = True,
    h: int = 2,
    include_initial_label: bool = True,
    label_type: str = "all 0",
    normalized: bool = True,
    wl_directed: bool | None = None,
    neighbor_mode: str = "out",
) -> np.ndarray:
    """
    Convenience function: build RVGs from time series and compute a WL kernel matrix.
    """
    graphs = [
        make_rvg(
            series,
            time_window=time_window,
            directed=rvg_directed,
            adjacent_always=adjacent_always,
        )
        for series in series_list
    ]

    if wl_directed is None:
        wl_directed = rvg_directed

    return wl_kernel_matrix(
        graphs,
        h=h,
        include_initial_label=include_initial_label,
        label_type=label_type,
        normalized=normalized,
        directed=wl_directed,
        neighbor_mode=neighbor_mode,
    )


# Backward-compatible aliases matching older naming conventions.
cal_wl = wl_kernel
cal_wl_kernel = wl_kernel
pairwise_wl_kernel = wl_kernel_matrix
