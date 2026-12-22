import numpy as np
import pytest
from scipy.sparse import csr_matrix

from sparse_vs_dense.csr_implementation import (
    csr_matvec,
    csr_matvec_vectorized,
)


def test_csr_matvec_basic() -> None:
    data = [5.0, 2.0, 7.0, 3.0]
    indices = [2, 3, 0, 3]
    indptr = [0, 1, 2, 2, 4]
    vector = [1.0, 2.0, 3.0, 4.0]

    result = csr_matvec(
        data,
        indices,
        indptr,
        vector,
    )

    assert result == [15.0, 8.0, 0.0, 19.0]


def test_csr_matvec_empty_rows() -> None:
    data = [5.0]
    indices = [1]
    indptr = [0, 1, 1, 1]
    vector = [2.0, 3.0]

    result = csr_matvec(
        data,
        indices,
        indptr,
        vector,
    )

    assert result == [15.0, 0.0, 0.0]


def test_csr_matvec_rejects_empty_indptr() -> None:
    with pytest.raises(ValueError):
        csr_matvec([], [], [], [])


def test_csr_matvec_rejects_different_data_and_indices_lengths() -> None:
    with pytest.raises(ValueError):
        csr_matvec([5.0], [], [0, 1], [1.0])


def test_csr_matvec_rejects_nonzero_indptr_start() -> None:
    with pytest.raises(ValueError):
        csr_matvec([5.0], [0], [1, 1], [1.0])


def test_csr_matvec_rejects_decreasing_indptr() -> None:
    with pytest.raises(ValueError):
        csr_matvec([5.0], [0], [0, 1, 0], [1.0])


def test_csr_matvec_rejects_invalid_indptr_end() -> None:
    with pytest.raises(ValueError):
        csr_matvec([5.0], [0], [0, 0], [1.0])


def test_csr_matvec_rejects_invalid_column_index() -> None:
    with pytest.raises(ValueError):
        csr_matvec([5.0], [2], [0, 1], [1.0, 2.0])


def test_csr_matvec_matches_scipy() -> None:
    data = [5.0, 2.0, 7.0, 3.0]
    indices = [2, 3, 0, 3]
    indptr = [0, 1, 2, 2, 4]
    vector = [1.0, 2.0, 3.0, 4.0]

    scipy_matrix = csr_matrix(
        (data, indices, indptr),
        shape=(4, 4),
    )

    expected = scipy_matrix.dot(np.array(vector))

    result = csr_matvec(
        data,
        indices,
        indptr,
        vector,
    )

    assert np.allclose(result, expected, atol=1e-12)


def test_csr_matvec_matches_scipy_empty_matrix() -> None:
    data: list[float] = []
    indices: list[int] = []
    indptr = [0, 0, 0, 0]
    vector = [1.0, 2.0, 3.0]

    scipy_matrix = csr_matrix(
        (data, indices, indptr),
        shape=(3, 3),
    )

    expected = scipy_matrix.dot(np.array(vector))

    result = csr_matvec(
        data,
        indices,
        indptr,
        vector,
    )

    assert np.allclose(result, expected, atol=1e-12)


def test_csr_matvec_matches_scipy_rectangular_matrix() -> None:
    data = [2.0, 4.0, 3.0]
    indices = [0, 2, 1]
    indptr = [0, 2, 3]
    vector = [1.0, 2.0, 3.0]

    scipy_matrix = csr_matrix(
        (data, indices, indptr),
        shape=(2, 3),
    )

    expected = scipy_matrix.dot(np.array(vector))

    result = csr_matvec(
        data,
        indices,
        indptr,
        vector,
    )

    assert np.allclose(result, expected, atol=1e-12)


def test_csr_matvec_matches_scipy_random_matrix() -> None:
    rng = np.random.default_rng(42)

    dense_matrix = rng.random((20, 15))
    dense_matrix[dense_matrix < 0.8] = 0.0

    scipy_matrix = csr_matrix(dense_matrix)
    vector = rng.random(15)

    result = csr_matvec(
        scipy_matrix.data.tolist(),
        scipy_matrix.indices.tolist(),
        scipy_matrix.indptr.tolist(),
        vector.tolist(),
    )

    expected = scipy_matrix.dot(vector)

    assert np.allclose(result, expected, atol=1e-12)

def test_csr_matvec_vectorized_basic() -> None:
    data = [5.0, 2.0, 7.0, 3.0]
    indices = [2, 3, 0, 3]
    indptr = [0, 1, 2, 2, 4]
    vector = [1.0, 2.0, 3.0, 4.0]

    result = csr_matvec_vectorized(
        data,
        indices,
        indptr,
        vector,
    )

    assert result == [15.0, 8.0, 0.0, 19.0]


def test_csr_matvec_vectorized_empty_rows() -> None:
    data = [5.0]
    indices = [1]
    indptr = [0, 1, 1, 1]
    vector = [2.0, 3.0]

    result = csr_matvec_vectorized(
        data,
        indices,
        indptr,
        vector,
    )

    assert result == [15.0, 0.0, 0.0]


def test_csr_matvec_vectorized_empty_matrix() -> None:
    data: list[float] = []
    indices: list[int] = []
    indptr = [0, 0, 0, 0]
    vector = [1.0, 2.0, 3.0]

    result = csr_matvec_vectorized(
        data,
        indices,
        indptr,
        vector,
    )

    assert result == [0.0, 0.0, 0.0]


def test_csr_matvec_vectorized_matches_python() -> None:
    rng = np.random.default_rng(42)

    dense_matrix = rng.random((20, 15))
    dense_matrix[dense_matrix < 0.8] = 0.0

    scipy_matrix = csr_matrix(dense_matrix)
    data = scipy_matrix.data.tolist()
    indices = scipy_matrix.indices.tolist()
    indptr = scipy_matrix.indptr.tolist()
    vector = rng.random(15).tolist()

    expected = csr_matvec(
        data,
        indices,
        indptr,
        vector,
    )

    result = csr_matvec_vectorized(
        data,
        indices,
        indptr,
        vector,
    )

    assert np.allclose(result, expected, atol=1e-12)


def test_csr_matvec_vectorized_matches_scipy() -> None:
    rng = np.random.default_rng(42)

    dense_matrix = rng.random((20, 15))
    dense_matrix[dense_matrix < 0.8] = 0.0

    scipy_matrix = csr_matrix(dense_matrix)
    vector = rng.random(15)

    result = csr_matvec_vectorized(
        scipy_matrix.data.tolist(),
        scipy_matrix.indices.tolist(),
        scipy_matrix.indptr.tolist(),
        vector.tolist(),
    )

    expected = scipy_matrix.dot(vector)

    assert np.allclose(result, expected, atol=1e-12)


def test_csr_matvec_vectorized_rejects_invalid_column_index() -> None:
    with pytest.raises(ValueError):
        csr_matvec_vectorized(
            [5.0],
            [2],
            [0, 1],
            [1.0, 2.0],
        )
