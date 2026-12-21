import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh


def symmetrize_adjacency(
    adjacency: sp.csr_matrix,
) -> sp.csr_matrix:
    """Build a symmetric adjacency matrix from a directed graph."""
    if adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("Adjacency matrix must be square.")

    symmetric = adjacency.maximum(adjacency.transpose())

    return sp.csr_matrix(symmetric)


def compute_laplacian(
    adjacency: sp.csr_matrix,
) -> sp.csr_matrix:
    """Compute the combinatorial Laplacian of an undirected graph."""
    if adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("Adjacency matrix must be square.")

    if not np.array_equal(adjacency.toarray(), adjacency.toarray().T):
        raise ValueError("Adjacency matrix must be symmetric.")

    matrix = adjacency.copy()
    matrix.setdiag(0)
    matrix.eliminate_zeros()

    result = laplacian(matrix, normed=False)

    return sp.csr_matrix(result)


def spectral_embedding(
    laplacian_matrix: sp.csr_matrix,
    dimensions: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a graph onto the eigenvectors of its smallest
    positive Laplacian eigenvalues.
    """
    if laplacian_matrix.shape[0] != laplacian_matrix.shape[1]:
        raise ValueError("Laplacian matrix must be square.")

    if dimensions <= 0:
        raise ValueError("Dimensions must be positive.")

    if dimensions >= laplacian_matrix.shape[0]:
        raise ValueError(
            "Dimensions must be smaller than the matrix size."
        )

    eigenvalues, eigenvectors = eigsh(
        laplacian_matrix,
        k=dimensions + 1,
        which="SM",
    )

    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    positive_indices = np.flatnonzero(eigenvalues > 1e-10)

    if len(positive_indices) < dimensions:
        raise ValueError(
            "Not enough positive eigenvalues were computed."
        )

    selected_indices = positive_indices[:dimensions]

    return (
        eigenvalues[selected_indices],
        eigenvectors[:, selected_indices],
    )


def compute_normalized_laplacian(
    adjacency: sp.csr_matrix,
) -> sp.csr_matrix:
    """Compute the normalized Laplacian of an undirected graph."""
    if adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("Adjacency matrix must be square.")

    if not np.array_equal(adjacency.toarray(), adjacency.toarray().T):
        raise ValueError("Adjacency matrix must be symmetric.")

    matrix = adjacency.copy()
    matrix.setdiag(0)
    matrix.eliminate_zeros()

    result = laplacian(matrix, normed=True)

    return sp.csr_matrix(result)
