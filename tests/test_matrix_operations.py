import numpy as np
import pytest

from sparse_vs_dense.matrix_operations import (
    matrix_condition_number,
    matrix_determinant,
    matrix_multiply,
    matrix_trace,
    solve_linear_system,
)


def test_matrix_multiply_square():
    matrix_a = [
        [1.0, 2.0],
        [3.0, 4.0],
    ]

    matrix_b = [
        [5.0, 6.0],
        [7.0, 8.0],
    ]

    expected = [
        [19.0, 22.0],
        [43.0, 50.0],
    ]

    assert matrix_multiply(matrix_a, matrix_b) == expected


def test_matrix_multiply_rectangular():
    matrix_a = [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
    ]

    matrix_b = [
        [7.0, 8.0],
        [9.0, 10.0],
        [11.0, 12.0],
    ]

    expected = [
        [58.0, 64.0],
        [139.0, 154.0],
    ]

    assert matrix_multiply(matrix_a, matrix_b) == expected


def test_matrix_multiply_incompatible_dimensions():
    matrix_a = [[1.0, 2.0]]
    matrix_b = [[3.0, 4.0]]

    with pytest.raises(ValueError):
        matrix_multiply(matrix_a, matrix_b)


def test_matrix_multiply_empty_matrix():
    with pytest.raises(ValueError):
        matrix_multiply([], [[1.0]])


def test_matrix_multiply_ragged_matrix():
    matrix_a = [
        [1.0, 2.0],
        [3.0],
    ]

    with pytest.raises(ValueError):
        matrix_multiply(matrix_a, [[1.0], [2.0]])



def test_matrix_trace():
    matrix = [
        [2.0, 5.0, 1.0],
        [3.0, 4.0, 7.0],
        [8.0, 6.0, 9.0],
    ]

    assert matrix_trace(matrix) == 15.0


def test_matrix_trace_single_element():
    assert matrix_trace([[5.0]]) == 5.0


def test_matrix_trace_empty_matrix():
    with pytest.raises(ValueError):
        matrix_trace([])


def test_matrix_trace_non_square_matrix():
    matrix = [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
    ]

    with pytest.raises(ValueError):
        matrix_trace(matrix)

def test_matrix_determinant_2x2():
    matrix = [
        [3.0, 2.0],
        [1.0, 4.0],
    ]

    assert matrix_determinant(matrix) == pytest.approx(10.0)


def test_matrix_determinant_3x3():
    matrix = [
        [1.0, 2.0, 3.0],
        [0.0, 4.0, 5.0],
        [1.0, 0.0, 6.0],
    ]

    assert matrix_determinant(matrix) == pytest.approx(22.0)


def test_matrix_determinant_singular():
    matrix = [
        [2.0, 4.0],
        [1.0, 2.0],
    ]

    assert matrix_determinant(matrix) == 0.0


def test_matrix_determinant_requires_row_swap():
    matrix = [
        [0.0, 1.0],
        [2.0, 3.0],
    ]

    assert matrix_determinant(matrix) == pytest.approx(-2.0)


def test_matrix_determinant_single_element():
    assert matrix_determinant([[5.0]]) == pytest.approx(5.0)


def test_matrix_determinant_empty_matrix():
    with pytest.raises(ValueError):
        matrix_determinant([])


def test_matrix_determinant_non_square():
    matrix = [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ]

    with pytest.raises(ValueError):
        matrix_determinant(matrix)


def test_matrix_multiply_matches_numpy():
    matrix_a = [[1, 2], [3, 4]]
    matrix_b = [[5, 6], [7, 8]]

    result = matrix_multiply(matrix_a, matrix_b)
    expected = np.array(matrix_a) @ np.array(matrix_b)

    assert np.allclose(result, expected)


def test_matrix_trace_matches_numpy():
    matrix = [[1, 2], [3, 4]]

    result = matrix_trace(matrix)
    expected = np.trace(np.array(matrix))

    assert result == expected


def test_matrix_determinant_matches_numpy():
    matrix = [[1, 2], [3, 4]]

    result = matrix_determinant(matrix)
    expected = np.linalg.det(np.array(matrix))

    assert result == pytest.approx(expected)


def test_matrix_condition_number_identity():
    matrix = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    assert matrix_condition_number(matrix) == pytest.approx(1.0)


def test_matrix_condition_number_ill_conditioned():
    matrix = [
        [1.0, 0.0],
        [0.0, 1e-8],
    ]

    result = matrix_condition_number(matrix)

    assert result == pytest.approx(1e8)


def test_matrix_condition_number_singular():
    matrix = [
        [1.0, 2.0],
        [2.0, 4.0],
    ]

    result = matrix_condition_number(matrix)

    assert result == float("inf")


def test_matrix_condition_number_empty_matrix():
    with pytest.raises(ValueError):
        matrix_condition_number([])


def test_matrix_condition_number_non_square():
    matrix = [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ]

    with pytest.raises(ValueError):
        matrix_condition_number(matrix)


def test_solve_linear_system():
    matrix = [
        [2.0, 1.0],
        [1.0, 1.0],
    ]
    vector = [5.0, 3.0]

    result = solve_linear_system(matrix, vector)

    assert result == pytest.approx([2.0, 1.0])


def test_solve_linear_system_singular_matrix():
    matrix = [
        [1.0, 2.0],
        [2.0, 4.0],
    ]
    vector = [3.0, 6.0]

    with pytest.raises(np.linalg.LinAlgError):
        solve_linear_system(matrix, vector)


def test_solve_linear_system_incompatible_dimensions():
    matrix = [
        [1.0, 2.0],
        [3.0, 4.0],
    ]
    vector = [1.0, 2.0, 3.0]

    with pytest.raises(ValueError):
        solve_linear_system(matrix, vector)


def test_solve_linear_system_non_square_matrix():
    matrix = [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ]
    vector = [1.0, 2.0, 3.0]

    with pytest.raises(ValueError):
        solve_linear_system(matrix, vector)
