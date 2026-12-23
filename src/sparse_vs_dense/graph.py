from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import scipy.sparse as sp


def load_directed_graph(path: str | Path) -> nx.DiGraph[Any]:
    """Load a directed graph from an edge-list text file.

    Each line must contain two integer node identifiers.
    """
    graph: nx.DiGraph[Any] = nx.DiGraph()

    nx.read_edgelist(
        path,
        create_using=graph,
        nodetype=int,
        data=False,
    )

    return graph


def adjacency_matrix(graph: nx.DiGraph[Any]) -> sp.csr_matrix:
    """Build the CSR adjacency matrix of a directed graph."""
    matrix = nx.to_scipy_sparse_array(
        graph,
        nodelist=sorted(graph.nodes()),
        dtype=np.dtype(np.float64),
        format="csr",
    )

    return sp.csr_matrix(matrix)
