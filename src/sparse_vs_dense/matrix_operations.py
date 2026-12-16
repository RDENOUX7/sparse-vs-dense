import numpy as np


def matrix_multiply(
    matrix_a: list[list[float]],
    matrix_b: list[list[float]],
) -> list[list[float]]:
    """Multiply two matrices using the classical algorithm.

    Args:
        matrix_a: First matrix of dimensions m x n.
        matrix_b: Second matrix of dimensions n x p.

    Returns:
        The product matrix of dimensions m x p.

    Raises:
        ValueError: If either matrix is empty, ragged,
            or if their dimensions are incompatible.
    """
    if not matrix_a or not matrix_b:
        raise ValueError("Matrices must not be empty.")

    if not matrix_a[0] or not matrix_b[0]:
        raise ValueError("Matrices must not contain empty rows.")

    columns_a = len(matrix_a[0])
    columns_b = len(matrix_b[0])

    if any(len(row) != columns_a for row in matrix_a):
        raise ValueError("Matrix A must be rectangular.")

    if any(len(row) != columns_b for row in matrix_b):
        raise ValueError("Matrix B must be rectangular.")

    if columns_a != len(matrix_b):
        raise ValueError(
            "Incompatible dimensions for matrix multiplication."
        )

    rows_a = len(matrix_a)
    rows_b = len(matrix_b)

    result = [
        [0.0 for _ in range(columns_b)]
        for _ in range(rows_a)
    ]

    for i in range(rows_a):
        for j in range(columns_b):
            for k in range(rows_b):
                result[i][j] += matrix_a[i][k] * matrix_b[k][j]

    return result


def matrix_trace(matrix: list[list[float]]) -> float:
    """Calculate the trace of a square matrix.

    Args:
        matrix: A non-empty square matrix.

    Returns:
        The sum of the diagonal elements.

    Raises:
        ValueError: If the matrix is empty, ragged or not square.
    """
    if not matrix:
        raise ValueError("Matrix must not be empty.")

    size = len(matrix)

    if any(len(row) != size for row in matrix):
        raise ValueError("Matrix must be square.")

    return sum(matrix[i][i] for i in range(size))


def matrix_determinant(matrix: list[list[float]]) -> float:
    """Calculate the determinant using Gaussian elimination.

    Partial pivoting is used to improve numerical stability.

    Args:
        matrix: A non-empty square matrix.

    Returns:
        The determinant of the matrix.

    Raises:
        ValueError: If the matrix is empty, ragged or not square.
    """
    if not matrix:
        raise ValueError("Matrix must not be empty.")

    size = len(matrix)

    if any(len(row) != size for row in matrix):
        raise ValueError("Matrix must be square.")

    # Work on a copy to preserve the original matrix.
    working_matrix = [row.copy() for row in matrix]

    determinant = 1.0

    for i in range(size):
        # Find the row with the largest absolute pivot.
        pivot_row = max(
            range(i, size),
            key=lambda row: abs(working_matrix[row][i]),
        )

        # A zero pivot means the matrix is singular.
        if working_matrix[pivot_row][i] == 0.0:
            return 0.0

        # Swap rows when necessary.
        if pivot_row != i:
            working_matrix[i], working_matrix[pivot_row] = (
                working_matrix[pivot_row],
                working_matrix[i],
            )
            determinant *= -1.0

        pivot = working_matrix[i][i]
        determinant *= pivot

        # Eliminate elements below the pivot.
        for j in range(i + 1, size):
            factor = working_matrix[j][i] / pivot

            for k in range(i + 1, size):
                working_matrix[j][k] -= (
                    factor * working_matrix[i][k]
                )

            working_matrix[j][i] = 0.0

    return determinant



def matrix_condition_number(
    matrix: list[list[float]],
) -> float:
    """Calculate the condition number using the 2-norm.

    Args:
        matrix: A non-empty square matrix.

    Returns:
        The condition number of the matrix.
        Returns infinity if the matrix is singular.

    Raises:
        ValueError: If the matrix is empty, ragged or not square.
    """
    if not matrix:
        raise ValueError("Matrix must not be empty.")

    size = len(matrix)

    if any(len(row) != size for row in matrix):
        raise ValueError("Matrix must be square.")

    array = np.array(matrix, dtype=float)

    condition_number = float(np.linalg.cond(array, p=2))

    if not np.isfinite(condition_number):
        return float("inf")

    singular_values = np.linalg.svd(
        array,
        compute_uv=False,
    )

    tolerance = (
        np.finfo(float).eps
        * size
        * singular_values[0]
    )

    if singular_values[-1] <= tolerance:
        return float("inf")

    return condition_number



def solve_linear_system(
    matrix: list[list[float]],
    vector: list[float],
) -> list[float]:
    """Solve a linear system Ax = b without explicit inversion.

    Args:
        matrix: A non-empty square matrix A.
        vector: The right-hand side vector b.

    Returns:
        The solution vector x.

    Raises:
        ValueError: If the matrix is empty, ragged or not square,
            or if the vector dimensions are incompatible.
        numpy.linalg.LinAlgError: If the matrix is singular.
    """
    if not matrix:
        raise ValueError("Matrix must not be empty.")

    size = len(matrix)

    if any(len(row) != size for row in matrix):
        raise ValueError("Matrix must be square.")

    if len(vector) != size:
        raise ValueError(
            "Vector dimensions must match the matrix."
        )

    array = np.array(matrix, dtype=float)
    right_hand_side = np.array(vector, dtype=float)

    solution = np.linalg.solve(array, right_hand_side)

    return [float(value) for value in solution]
