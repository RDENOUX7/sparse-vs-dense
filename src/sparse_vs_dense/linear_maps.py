
def matrix_rank(matrix: list[list[float]]) -> int:
    """Calculate the rank of a matrix using Gaussian elimination.

    Args:
        matrix: A non-empty rectangular matrix.

    Returns:
        The rank of the matrix.

    Raises:
        ValueError: If the matrix is empty or not rectangular.
    """
    if not matrix or not matrix[0]:
        raise ValueError("Matrix must not be empty.")

    rows = len(matrix)
    columns = len(matrix[0])

    if any(len(row) != columns for row in matrix):
        raise ValueError("Matrix must be rectangular.")

    working_matrix = [row.copy() for row in matrix]

    rank = 0
    tolerance = 1e-12

    for column in range(columns):
        pivot_row = max(
            range(rank, rows),
            key=lambda row: abs(working_matrix[row][column]),
            default=rank,
        )

        if rank >= rows:
            break

        if abs(working_matrix[pivot_row][column]) < tolerance:
            continue

        working_matrix[rank], working_matrix[pivot_row] = (
            working_matrix[pivot_row],
            working_matrix[rank],
        )

        pivot = working_matrix[rank][column]

        for row in range(rank + 1, rows):
            factor = working_matrix[row][column] / pivot

            for col in range(column, columns):
                working_matrix[row][col] -= (
                    factor * working_matrix[rank][col]
                )

        rank += 1

        if rank == rows:
            break

    return rank


def matrix_null_space(
    matrix: list[list[float]],
) -> list[list[float]]:
    """Calculate a basis of the null space using Gauss-Jordan elimination.

    Args:
        matrix: A non-empty rectangular matrix.

    Returns:
        A list of basis vectors of the null space.

    Raises:
        ValueError: If the matrix is empty or not rectangular.
    """
    if not matrix or not matrix[0]:
        raise ValueError("Matrix must not be empty.")

    rows = len(matrix)
    columns = len(matrix[0])

    if any(len(row) != columns for row in matrix):
        raise ValueError("Matrix must be rectangular.")

    working_matrix = [row.copy() for row in matrix]

    scale = max(
    	abs(value)
    	for row in working_matrix
    	for value in row
    )

    tolerance = 1e-12 * scale if scale > 0 else 0.0
    pivot_columns: list[int] = []
    pivot_row = 0

    for column in range(columns):
        if pivot_row >= rows:
            break

        best_row = max(
            range(pivot_row, rows),
            key=lambda row: abs(working_matrix[row][column]),
        )

        if abs(working_matrix[best_row][column]) <= tolerance:
            continue

        working_matrix[pivot_row], working_matrix[best_row] = (
            working_matrix[best_row],
            working_matrix[pivot_row],
        )

        pivot = working_matrix[pivot_row][column]

        working_matrix[pivot_row] = [
            value / pivot for value in working_matrix[pivot_row]
        ]

        for row in range(rows):
            if row == pivot_row:
                continue

            factor = working_matrix[row][column]

            for col in range(columns):
                working_matrix[row][col] -= (
                    factor * working_matrix[pivot_row][col]
                )

        pivot_columns.append(column)
        pivot_row += 1

    free_columns = [
        column
        for column in range(columns)
        if column not in pivot_columns
    ]

    null_space: list[list[float]] = []

    for free_column in free_columns:
        vector = [0.0] * columns
        vector[free_column] = 1.0

        for row, pivot_column in enumerate(pivot_columns):
            vector[pivot_column] = -working_matrix[row][free_column]

        null_space.append(vector)

    return null_space



def matrix_column_space(
    matrix: list[list[float]],
) -> list[list[float]]:
    """Calculate a basis of the column space.

    Args:
        matrix: A non-empty rectangular matrix.

    Returns:
        A list of linearly independent columns from the original matrix.

    Raises:
        ValueError: If the matrix is empty or not rectangular.
    """
    if not matrix or not matrix[0]:
        raise ValueError("Matrix must not be empty.")

    rows = len(matrix)
    columns = len(matrix[0])

    if any(len(row) != columns for row in matrix):
        raise ValueError("Matrix must be rectangular.")

    working_matrix = [row.copy() for row in matrix]

    scale = max(
        abs(value)
        for row in working_matrix
        for value in row
    )

    tolerance = 1e-12 * scale if scale > 0 else 0.0

    pivot_columns: list[int] = []
    pivot_row = 0

    for column in range(columns):
        if pivot_row >= rows:
            break

        best_row = max(
            range(pivot_row, rows),
            key=lambda row: abs(working_matrix[row][column]),
        )

        if abs(working_matrix[best_row][column]) <= tolerance:
            continue

        working_matrix[pivot_row], working_matrix[best_row] = (
            working_matrix[best_row],
            working_matrix[pivot_row],
        )

        pivot = working_matrix[pivot_row][column]

        for row in range(pivot_row + 1, rows):
            factor = working_matrix[row][column] / pivot

            for col in range(columns):
                working_matrix[row][col] -= (
                    factor * working_matrix[pivot_row][col]
                )

        pivot_columns.append(column)
        pivot_row += 1

    return [
        [matrix[row][column] for row in range(rows)]
        for column in pivot_columns
    ]
