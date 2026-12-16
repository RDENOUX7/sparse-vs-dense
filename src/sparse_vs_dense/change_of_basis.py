from sparse_vs_dense.matrix_operations import matrix_multiply


def change_of_basis_matrix(
    basis: list[list[float]],
) -> list[list[float]]:
    """Build the change-of-basis matrix from a list of basis vectors.

    Args:
        basis: Basis vectors represented as a list of vectors.

    Returns:
        Matrix whose columns are the basis vectors.

    Raises:
        ValueError: If the basis is empty or has incompatible dimensions.
    """
    if not basis or not basis[0]:
        raise ValueError("Basis must not be empty.")

    dimension = len(basis)

    if any(len(vector) != dimension for vector in basis):
        raise ValueError("Basis vectors must have compatible dimensions.")

    return [
        [basis[column][row] for column in range(dimension)]
        for row in range(dimension)
    ]

def _solve_linear_system(
    matrix: list[list[float]],
    vector: list[float],
) -> list[float]:
    """Solve a square linear system using Gaussian elimination.

    Args:
        matrix: Square coefficient matrix.
        vector: Right-hand-side vector.

    Returns:
        The solution vector.

    Raises:
        ValueError: If the system is invalid or singular.
    """
    if not matrix or not matrix[0]:
        raise ValueError("Matrix must not be empty.")

    size = len(matrix)

    if len(matrix) != len(matrix[0]) or len(vector) != size:
        raise ValueError("System dimensions are incompatible.")

    if any(len(row) != size for row in matrix):
        raise ValueError("Matrix must be square.")

    augmented = [
        matrix[row].copy() + [vector[row]]
        for row in range(size)
    ]

    scale = max(
        abs(value)
        for row in matrix
        for value in row
    )

    tolerance = 1e-12 * scale if scale > 0 else 0.0

    for column in range(size):
        best_row = max(
            range(column, size),
            key=lambda row: abs(augmented[row][column]),
        )

        if abs(augmented[best_row][column]) <= tolerance:
            raise ValueError("Matrix is singular.")

        augmented[column], augmented[best_row] = (
            augmented[best_row],
            augmented[column],
        )

        pivot = augmented[column][column]

        for row in range(column + 1, size):
            factor = augmented[row][column] / pivot

            for col in range(column, size + 1):
                augmented[row][col] -= factor * augmented[column][col]

    solution = [0.0] * size

    for row in range(size - 1, -1, -1):
        solution[row] = (
            augmented[row][size]
            - sum(
                augmented[row][column] * solution[column]
                for column in range(row + 1, size)
            )
        ) / augmented[row][row]

    return solution


def standard_to_coordinates(
    basis: list[list[float]],
    coordinates: list[float],
) -> list[float]:
    """Convert standard coordinates to coordinates in a given basis.

    Args:
        basis: Basis vectors represented as a list of vectors.
        coordinates: Vector coordinates in the standard basis.

    Returns:
        Vector coordinates in the given basis.

    Raises:
        ValueError: If dimensions are incompatible or the basis is singular.
    """
    passage_matrix = change_of_basis_matrix(basis)

    return _solve_linear_system(passage_matrix, coordinates)


def coordinates_to_standard(
    basis: list[list[float]],
    coordinates: list[float],
) -> list[float]:
    """Convert coordinates from a given basis to standard coordinates.

    Args:
        basis: Basis vectors represented as a list of vectors.
        coordinates: Vector coordinates in the given basis.

    Returns:
        Vector coordinates in the standard basis.

    Raises:
        ValueError: If the coordinate dimension does not match the basis.
    """
    passage_matrix = change_of_basis_matrix(basis)

    if len(coordinates) != len(basis):
        raise ValueError(
            "Coordinate dimension must match the basis dimension."
        )

    coordinate_matrix = [[value] for value in coordinates]

    result = matrix_multiply(passage_matrix, coordinate_matrix)

    return [row[0] for row in result]



def similarity_transform(
    matrix: list[list[float]],
    basis: list[list[float]],
) -> list[list[float]]:
    """Represent a linear transformation in another basis.

    Args:
        matrix: Transformation matrix in the standard basis.
        basis: New basis represented as a list of vectors.

    Returns:
        Transformation matrix in the new basis.

    Raises:
        ValueError: If matrix and basis dimensions are incompatible
            or if the basis is singular.
    """
    passage_matrix = change_of_basis_matrix(basis)

    dimension = len(passage_matrix)

    if (
        len(matrix) != dimension
        or any(len(row) != dimension for row in matrix)
    ):
        raise ValueError(
            "Transformation matrix must match the basis dimension."
        )

    transformed_matrix = matrix_multiply(matrix, passage_matrix)

    result_columns = []

    for column in range(dimension):
        right_hand_side = [
            transformed_matrix[row][column]
            for row in range(dimension)
        ]

        solution = _solve_linear_system(
            passage_matrix,
            right_hand_side,
        )

        result_columns.append(solution)

    return [
        [result_columns[column][row] for column in range(dimension)]
        for row in range(dimension)
    ]
