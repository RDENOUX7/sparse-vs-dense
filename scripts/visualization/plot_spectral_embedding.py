from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy.sparse as sp

from sparse_vs_dense.graph import adjacency_matrix, load_directed_graph
from sparse_vs_dense.spectral_analysis import (
    compute_laplacian,
    compute_normalized_laplacian,
    spectral_embedding,
    symmetrize_adjacency,
)


def load_main_component() -> tuple[nx.Graph[int, dict[str, Any], dict[str, Any]], list[int]]:
    """Load the main connected component of the Email-Eu-core graph."""
    data_path = Path("data/raw/email-Eu-core.txt")

    directed_graph = load_directed_graph(data_path)
    adjacency = adjacency_matrix(directed_graph)

    symmetric_adjacency = symmetrize_adjacency(adjacency)
    symmetric_adjacency.setdiag(0)
    symmetric_adjacency.eliminate_zeros()

    graph = nx.from_scipy_sparse_array(symmetric_adjacency)

    main_component_nodes = max(
        nx.connected_components(graph),
        key=len,
    )

    main_graph = graph.subgraph(main_component_nodes).copy()

    return main_graph, sorted(main_graph.nodes())

def compute_embedding(
    graph: nx.Graph[int, dict[str, Any], dict[str, Any]],
    nodes: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the two-dimensional spectral embedding of a graph."""
    adjacency = nx.to_scipy_sparse_array(
        graph,
        nodelist=nodes,
        dtype=np.dtype(np.float64),
        format="csr",
    )
    adjacency_matrix = sp.csr_matrix(adjacency)

    laplacian_matrix = compute_laplacian(adjacency_matrix)

    eigenvalues, eigenvectors = spectral_embedding(
        laplacian_matrix,
        dimensions=2,
    )

    return eigenvalues, eigenvectors


def compute_normalized_embedding(
    graph: nx.Graph[int, dict[str, Any], dict[str, Any]],
    nodes: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the normalized spectral embedding of a graph."""
    adjacency = nx.to_scipy_sparse_array(
        graph,
        nodelist=nodes,
        dtype=np.dtype(np.float64),
        format="csr",
    )
    adjacency_matrix = sp.csr_matrix(adjacency)

    laplacian_matrix = compute_normalized_laplacian(adjacency_matrix)

    eigenvalues, eigenvectors = spectral_embedding(
        laplacian_matrix,
        dimensions=2,
    )

    return eigenvalues, eigenvectors


def plot_embedding(
    #nodes: list[int],
    eigenvectors: np.ndarray,
    output_path: Path,
) -> None:
    """Plot and save the two-dimensional spectral embedding."""
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(
        eigenvectors[:, 0],
        eigenvectors[:, 1],
        s=12,
        alpha=0.7,
    )

    ax.set_title("Projection spectrale du graphe Email-Eu-core")
    ax.set_xlabel("Vecteur propre 1")
    ax.set_ylabel("Vecteur propre 2")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def analyze_embedding(
    name: str,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    graph: nx.Graph[int, dict[str, Any], dict[str, Any]],
    nodes: list[int],
) -> None:
    """Display spectral embedding diagnostics."""
    print(f"\n{'=' * 60}")
    print(name)
    print(f"{'=' * 60}")

    print(f"Valeurs propres : {eigenvalues}")

    print("\nStatistiques des coordonnées :")

    for dimension in range(2):
        coordinates = eigenvectors[:, dimension]

        print(f"\nVecteur propre {dimension + 1} :")
        print(f"Minimum : {np.min(coordinates):.6f}")
        print(f"Maximum : {np.max(coordinates):.6f}")
        print(f"Moyenne : {np.mean(coordinates):.6f}")
        print(f"Écart-type : {np.std(coordinates):.6f}")
        print(
            "Quantiles :",
            np.percentile(
                coordinates,
                [0, 25, 50, 75, 95, 99, 100],
            ),
        )

    print("\nSommets ayant les coordonnées les plus importantes :")

    degrees = dict(graph.degree())

    for dimension in range(2):
        coordinates = eigenvectors[:, dimension]
        largest_indices = np.argsort(np.abs(coordinates))[-10:][::-1]

        print(f"\nVecteur propre {dimension + 1} :")

        for index in largest_indices:
            node = nodes[index]

            print(
                f"Nœud {node} | "
                f"Coordonnée : {coordinates[index]:.6f} | "
                f"Degré : {degrees[node]}"
            )

    print("\nMesure de localisation :")

    for dimension in range(2):
        vector = eigenvectors[:, dimension]
        ipr = np.sum(vector**4)
        effective_support = 1.0 / ipr

        print(f"Vecteur propre {dimension + 1} :")
        print(f"  IPR : {ipr:.6f}")
        print(f"  Support effectif : {effective_support:.2f} sommets")


if __name__ == "__main__":
    main_graph, nodes = load_main_component()

    output_directory = Path("docs/figures")
    output_directory.mkdir(parents=True, exist_ok=True)

    # Laplacien combinatoire
    eigenvalues, eigenvectors = compute_embedding(
        main_graph,
        nodes,
    )

    analyze_embedding(
        "Laplacien combinatoire",
        eigenvalues,
        eigenvectors,
        main_graph,
        nodes,
    )

    plot_embedding(
        eigenvectors,
        output_directory / "spectral_embedding_combinatorial.png",
    )

    # Laplacien normalisé
    normalized_eigenvalues, normalized_eigenvectors = (
        compute_normalized_embedding(
            main_graph,
            nodes,
        )
    )

    analyze_embedding(
        "Laplacien normalisé",
        normalized_eigenvalues,
        normalized_eigenvectors,
        main_graph,
        nodes,
    )

    plot_embedding(
        normalized_eigenvectors,
        output_directory / "spectral_embedding_normalized.png",
    )
