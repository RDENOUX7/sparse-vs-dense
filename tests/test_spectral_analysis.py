import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse import csr_matrix

from sparse_vs_dense.spectral_analysis import (
    compute_laplacian,
    compute_normalized_laplacian,
    spectral_embedding,
    symmetrize_adjacency,
)


def test_symmetrize_adjacency() -> None:
    adjacency = csr_matrix(
        [
            [1, 1, 0],
            [0, 0, 1],
            [0, 0, 0],
        ],
        dtype=float,
    )

    result = symmetrize_adjacency(adjacency)

    expected = csr_matrix(
        [
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 0],
        ],
        dtype=float,
    )

    assert isinstance(result, csr_matrix)
    assert np.array_equal(result.toarray(), expected.toarray())
    assert np.array_equal(result.toarray(), result.toarray().T)


def test_symmetrize_adjacency_preserves_self_loops() -> None:
    adjacency = csr_matrix(
        [
            [1, 1],
            [0, 1],
        ],
        dtype=float,
    )

    result = symmetrize_adjacency(adjacency)

    assert result[0, 0] == 1
    assert result[1, 1] == 1


def test_symmetrize_adjacency_does_not_modify_input() -> None:
    adjacency = csr_matrix(
        [
            [0, 1],
            [0, 0],
        ],
        dtype=float,
    )

    original = adjacency.toarray().copy()

    symmetrize_adjacency(adjacency)

    assert np.array_equal(adjacency.toarray(), original)


def test_symmetrize_adjacency_rejects_non_square_matrix() -> None:
    adjacency = csr_matrix([[0, 1, 0], [1, 0, 1]])

    with pytest.raises(ValueError, match="square"):
        symmetrize_adjacency(adjacency)


def test_compute_laplacian() -> None:
    adjacency = csr_matrix(
        [
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0],
        ],
        dtype=float,
    )

    result = compute_laplacian(adjacency)

    expected = np.array(
        [
            [1, -1, 0],
            [-1, 2, -1],
            [0, -1, 1],
        ],
        dtype=float,
    )

    assert isinstance(result, csr_matrix)
    assert np.array_equal(result.toarray(), expected)


def test_compute_laplacian_has_zero_row_sums() -> None:
    adjacency = csr_matrix(
        [
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0],
        ],
        dtype=float,
    )

    result = compute_laplacian(adjacency)

    assert np.allclose(result.toarray().sum(axis=1), 0)


def test_compute_laplacian_rejects_non_symmetric_matrix() -> None:
    adjacency = csr_matrix(
        [
            [0, 1],
            [0, 0],
        ],
        dtype=float,
    )

    with pytest.raises(ValueError, match="symmetric"):
        compute_laplacian(adjacency)


def test_compute_laplacian_ignores_self_loops() -> None:
    adjacency = csr_matrix(
        [
            [1, 1],
            [1, 1],
        ],
        dtype=float,
    )

    result = compute_laplacian(adjacency)

    expected = np.array(
        [
            [1, -1],
            [-1, 1],
        ],
        dtype=float,
    )

    assert np.array_equal(result.toarray(), expected)

def test_spectral_embedding_returns_two_eigenpairs() -> None:
    adjacency = sp.csr_matrix(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    laplacian_matrix = compute_laplacian(adjacency)

    eigenvalues, eigenvectors = spectral_embedding(laplacian_matrix)

    assert eigenvalues.shape == (2,)
    assert eigenvectors.shape == (4, 2)
    assert np.all(eigenvalues > 0)


def test_spectral_embedding_vectors_are_normalized() -> None:
    adjacency = sp.csr_matrix(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    laplacian_matrix = compute_laplacian(adjacency)

    _, eigenvectors = spectral_embedding(laplacian_matrix)

    norms = np.linalg.norm(eigenvectors, axis=0)

    assert np.allclose(norms, 1.0)


def test_spectral_embedding_rejects_invalid_dimensions() -> None:
    laplacian_matrix = sp.eye(3, format="csr")

    with pytest.raises(ValueError):
        spectral_embedding(laplacian_matrix, dimensions=0)

    with pytest.raises(ValueError):
        spectral_embedding(laplacian_matrix, dimensions=3)


def test_compute_normalized_laplacian() -> None:
    adjacency = csr_matrix(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ]
    )

    result = compute_normalized_laplacian(adjacency)

    expected = np.array(
        [
            [1.0, -1.0 / np.sqrt(2.0), 0.0],
            [-1.0 / np.sqrt(2.0), 1.0, -1.0 / np.sqrt(2.0)],
            [0.0, -1.0 / np.sqrt(2.0), 1.0],
        ]
    )

    assert np.allclose(result.toarray(), expected)


def test_compute_normalized_laplacian_ignores_self_loops() -> None:
    adjacency = csr_matrix(
        [
            [1.0, 1.0],
            [1.0, 1.0],
        ]
    )

    result = compute_normalized_laplacian(adjacency)

    expected = np.array(
        [
            [1.0, -1.0],
            [-1.0, 1.0],
        ]
    )

    assert np.allclose(result.toarray(), expected)


def test_compute_normalized_laplacian_rejects_non_square_matrix() -> None:
    adjacency = csr_matrix(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
        ]
    )

    with pytest.raises(ValueError, match="square"):
        compute_normalized_laplacian(adjacency)


def test_compute_normalized_laplacian_rejects_non_symmetric_matrix() -> None:
    adjacency = csr_matrix(
        [
            [0.0, 1.0],
            [0.0, 0.0],
        ]
    )

    with pytest.raises(ValueError, match="symmetric"):
        compute_normalized_laplacian(adjacency)
