
import pytest

from sparse_vs_dense.linear_maps import (
    matrix_column_space,
    matrix_null_space,
    matrix_rank,
)


def test_matrix_rank_full_rank() -> None:
    matrix = [[1.0, 0.0], [0.0, 1.0]]

    assert matrix_rank(matrix) == 2


def test_matrix_rank_dependent_rows() -> None:
    matrix = [[1.0, 2.0], [2.0, 4.0]]

    assert matrix_rank(matrix) == 1


def test_matrix_rank_zero_matrix() -> None:
    matrix = [[0.0, 0.0], [0.0, 0.0]]

    assert matrix_rank(matrix) == 0


def test_matrix_rank_rectangular() -> None:
    matrix = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

    assert matrix_rank(matrix) == 2


def test_matrix_rank_rectangular_with_dependent_rows() -> None:
    matrix = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]]

    assert matrix_rank(matrix) == 1


def test_matrix_rank_empty_matrix() -> None:
    with pytest.raises(ValueError):
        matrix_rank([])


def test_matrix_rank_empty_row() -> None:
    with pytest.raises(ValueError):
        matrix_rank([[]])


def test_matrix_rank_ragged_matrix() -> None:
    with pytest.raises(ValueError):
        matrix_rank([[1, 2], [3]])


def test_matrix_rank_does_not_modify_input() -> None:
    matrix = [[1.0, 2.0], [2.0, 4.0]]
    original = [row.copy() for row in matrix]

    matrix_rank(matrix)

    assert matrix == original


def test_matrix_null_space_with_two_free_variables() -> None:
    matrix = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]

    result = matrix_null_space(matrix)

    expected = [
        [-2.0, 1.0, 0.0],
        [-3.0, 0.0, 1.0],
    ]

    assert result == expected


def test_matrix_null_space_full_rank() -> None:
    matrix = [[1.0, 0.0], [0.0, 1.0]]

    assert matrix_null_space(matrix) == []


def test_matrix_null_space_zero_matrix() -> None:
    matrix = [[0.0, 0.0], [0.0, 0.0]]

    assert matrix_null_space(matrix) == [
        [1.0, 0.0],
        [0.0, 1.0],
    ]


def test_matrix_null_space_rectangular() -> None:
    matrix = [[1.0, 2.0, 3.0], [0.0, 1.0, 1.0]]

    result = matrix_null_space(matrix)

    assert len(result) == 1
    assert result[0] == [-1.0, -1.0, 1.0]


def test_matrix_null_space_empty_matrix() -> None:
    with pytest.raises(ValueError):
        matrix_null_space([])


def test_matrix_null_space_ragged_matrix() -> None:
    with pytest.raises(ValueError):
        matrix_null_space([[1, 2], [3]])


def test_matrix_null_space_does_not_modify_input() -> None:
    matrix = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]
    original = [row.copy() for row in matrix]

    matrix_null_space(matrix)

    assert matrix == original

def test_matrix_null_space_is_scale_invariant() -> None:
    matrix = [
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
    ]

    scaled_matrix = [
        [value * 1e-15 for value in row]
        for row in matrix
    ]

    result = matrix_null_space(scaled_matrix)

    assert len(result) == 2

def test_matrix_null_space_vectors_satisfy_matrix_equation() -> None:
    matrix = [
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
    ]

    null_space = matrix_null_space(matrix)

    for vector in null_space:
        for row in matrix:
            product = sum(
                coefficient * value
                for coefficient, value in zip(row, vector)
            )

            assert product == pytest.approx(0.0, abs=1e-10)


def test_matrix_column_space_dependent_columns() -> None:
    matrix = [
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
    ]

    result = matrix_column_space(matrix)

    assert result == [[1.0, 2.0]]


def test_matrix_column_space_independent_columns() -> None:
    matrix = [
        [1.0, 2.0, 0.0],
        [0.0, 1.0, 1.0],
    ]

    result = matrix_column_space(matrix)

    assert result == [
        [1.0, 0.0],
        [2.0, 1.0],
    ]


def test_matrix_column_space_full_rank() -> None:
    matrix = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    assert matrix_column_space(matrix) == [
        [1.0, 0.0],
        [0.0, 1.0],
    ]


def test_matrix_column_space_zero_matrix() -> None:
    matrix = [
        [0.0, 0.0],
        [0.0, 0.0],
    ]

    assert matrix_column_space(matrix) == []


def test_matrix_column_space_rectangular() -> None:
    matrix = [
        [1.0, 2.0, 3.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
    ]

    result = matrix_column_space(matrix)

    assert result == [
        [1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
    ]


def test_matrix_column_space_empty_matrix() -> None:
    with pytest.raises(ValueError):
        matrix_column_space([])


def test_matrix_column_space_ragged_matrix() -> None:
    with pytest.raises(ValueError):
        matrix_column_space([[1.0, 2.0], [3.0]])


def test_matrix_column_space_does_not_modify_input() -> None:
    matrix = [
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
    ]

    original = [row.copy() for row in matrix]

    matrix_column_space(matrix)

    assert matrix == original

@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]],
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 0.0], [0.0, 0.0]],
        [[1.0, 2.0, 3.0], [0.0, 1.0, 1.0]],
        [[1.0], [2.0], [3.0]],
    ],
)
def test_rank_nullity_theorem(matrix: list[list[float]]) -> None:
    rank = matrix_rank(matrix)
    nullity = len(matrix_null_space(matrix))
    image_dimension = len(matrix_column_space(matrix))

    number_of_columns = len(matrix[0])

    assert rank == image_dimension
    assert rank + nullity == number_of_columns
