from itertools import pairwise

import numpy as np


def csr_matvec(
    data: list[float],
    indices: list[int],
    indptr: list[int],
    vector: list[float],
) -> list[float]:
    """Multiply a CSR sparse matrix by a dense vector.

    Args:
        data: Non-zero matrix values.
        indices: Column indices of non-zero values.
        indptr: Row pointer array.
        vector: Dense input vector.

    Returns:
        The resulting dense vector.

    Raises:
        ValueError: If the CSR structure or vector dimensions are invalid.
    """
    if not indptr:
        raise ValueError("indptr must not be empty.")

    if len(data) != len(indices):
        raise ValueError("data and indices must have the same length.")

    if indptr[0] != 0:
        raise ValueError("indptr must start at zero.")

    if any(
    	current > following
    	for current, following in pairwise(indptr)
    ):
        raise ValueError("indptr must be non-decreasing.")

    if indptr[-1] != len(data):
        raise ValueError("indptr must end at the number of stored values.")

    if any(column < 0 or column >= len(vector) for column in indices):
        raise ValueError("Column indices must match vector dimensions.")

    number_of_rows = len(indptr) - 1
    result = [0.0] * number_of_rows

    for row in range(number_of_rows):
        start = indptr[row]
        end = indptr[row + 1]

        for position in range(start, end):
            column = indices[position]
            value = data[position]

            result[row] += value * vector[column]

    return result

def csr_matvec_vectorized(
    data: list[float],
    indices: list[int],
    indptr: list[int],
    vector: list[float],
) -> list[float]:
    """Multiply a CSR sparse matrix by a dense vector using NumPy."""
    if not indptr:
        raise ValueError("indptr must not be empty.")

    if len(data) != len(indices):
        raise ValueError("data and indices must have the same length.")

    if indptr[0] != 0:
        raise ValueError("indptr must start at zero.")

    if any(
        current > following
        for current, following in pairwise(indptr)
    ):
        raise ValueError("indptr must be non-decreasing.")

    if indptr[-1] != len(data):
        raise ValueError("indptr must end at the number of stored values.")

    if any(column < 0 or column >= len(vector) for column in indices):
        raise ValueError("Column indices must match vector dimensions.")

    data_array = np.asarray(data, dtype=float)
    indices_array = np.asarray(indices, dtype=int)
    indptr_array = np.asarray(indptr, dtype=int)
    vector_array = np.asarray(vector, dtype=float)

    number_of_rows = len(indptr) - 1

    row_indices = np.repeat(
        np.arange(number_of_rows),
        np.diff(indptr_array),
    )

    products = data_array * vector_array[indices_array]

    result = np.bincount(
        row_indices,
        weights=products,
        minlength=number_of_rows,
    )

    return [float(value) for value in result]
