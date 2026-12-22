
import pytest

from sparse_vs_dense.change_of_basis import (
    change_of_basis_matrix,
    coordinates_to_standard,
    similarity_transform,
    standard_to_coordinates,
)
from sparse_vs_dense.linear_maps import matrix_rank
from sparse_vs_dense.matrix_operations import (
    matrix_determinant,
    matrix_trace,
)


def test_change_of_basis_matrix_canonical_basis() -> None:
    basis = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    assert change_of_basis_matrix(basis) == [
        [1.0, 0.0],
        [0.0, 1.0],
    ]


def test_change_of_basis_matrix_custom_basis() -> None:
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]

    assert change_of_basis_matrix(basis) == [
        [1.0, 1.0],
        [1.0, -1.0],
    ]


def test_change_of_basis_matrix_three_dimensions() -> None:
    basis = [
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
    ]

    assert change_of_basis_matrix(basis) == [
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
    ]


def test_change_of_basis_matrix_empty_basis() -> None:
    with pytest.raises(ValueError):
        change_of_basis_matrix([])


def test_change_of_basis_matrix_inconsistent_dimensions() -> None:
    with pytest.raises(ValueError):
        change_of_basis_matrix([[1.0, 0.0], [1.0]])


def test_change_of_basis_matrix_not_square() -> None:
    with pytest.raises(ValueError):
        change_of_basis_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
def test_coordinates_to_standard_custom_basis() -> None:
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]

    coordinates = [2.5, 0.5]

    result = coordinates_to_standard(basis, coordinates)

    assert result == [3.0, 2.0]


def test_coordinates_to_standard_canonical_basis() -> None:
    basis = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    coordinates = [3.0, 2.0]

    assert coordinates_to_standard(basis, coordinates) == [
        3.0,
        2.0,
    ]


def test_coordinates_to_standard_three_dimensions() -> None:
    basis = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]

    coordinates = [2.0, 3.0, 4.0]

    assert coordinates_to_standard(basis, coordinates) == [
        2.0,
        3.0,
        4.0,
    ]


def test_coordinates_to_standard_dimension_mismatch() -> None:
    basis = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    with pytest.raises(ValueError):
        coordinates_to_standard(basis, [1.0, 2.0, 3.0])
def test_standard_to_coordinates_custom_basis() -> None:
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]

    result = standard_to_coordinates(basis, [3.0, 2.0])

    assert result == pytest.approx([2.5, 0.5])


def test_standard_to_coordinates_canonical_basis() -> None:
    basis = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    result = standard_to_coordinates(basis, [3.0, 2.0])

    assert result == pytest.approx([3.0, 2.0])


def test_standard_to_coordinates_three_dimensions() -> None:
    basis = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]

    result = standard_to_coordinates(basis, [2.0, 3.0, 4.0])

    assert result == pytest.approx([2.0, 3.0, 4.0])


def test_standard_to_coordinates_dimension_mismatch() -> None:
    basis = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    with pytest.raises(ValueError):
        standard_to_coordinates(basis, [1.0, 2.0, 3.0])


def test_standard_to_coordinates_singular_basis() -> None:
    basis = [
        [1.0, 2.0],
        [2.0, 4.0],
    ]

    with pytest.raises(ValueError, match="singular"):
        standard_to_coordinates(basis, [3.0, 6.0])


def test_coordinate_conversion_round_trip() -> None:
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]
    original_coordinates = [2.5, 0.5]

    standard = coordinates_to_standard(basis, original_coordinates)
    result = standard_to_coordinates(basis, standard)

    assert result == pytest.approx(original_coordinates)


def test_coordinate_conversion_does_not_modify_inputs() -> None:
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]
    coordinates = [2.5, 0.5]

    original_basis = [vector.copy() for vector in basis]
    original_coordinates = coordinates.copy()

    coordinates_to_standard(basis, coordinates)
    standard_to_coordinates(basis, [3.0, 2.0])

    assert basis == original_basis
    assert coordinates == original_coordinates



def test_similarity_transform_custom_basis() -> None:
    matrix = [
        [2.0, 1.0],
        [0.0, 3.0],
    ]
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]

    result = similarity_transform(matrix, basis)

    expected = [
        [3.0, -1.0],
        [0.0, 2.0],
    ]

    for result_row, expected_row in zip(result, expected):
   	 assert result_row == pytest.approx(expected_row)


def test_similarity_transform_canonical_basis() -> None:
    matrix = [
        [2.0, 1.0],
        [0.0, 3.0],
    ]
    basis = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    result = similarity_transform(matrix, basis)

    for result_row, expected_row in zip(result, matrix):
    	assert result_row == pytest.approx(expected_row)


def test_similarity_transform_dimension_mismatch() -> None:
    matrix = [
        [1.0, 2.0],
        [3.0, 4.0],
    ]
    basis = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    with pytest.raises(ValueError, match="dimension"):
        similarity_transform(matrix, basis)


def test_similarity_transform_singular_basis() -> None:
    matrix = [
        [2.0, 1.0],
        [0.0, 3.0],
    ]
    basis = [
        [1.0, 2.0],
        [2.0, 4.0],
    ]

    with pytest.raises(ValueError, match="singular"):
        similarity_transform(matrix, basis)



def test_similarity_transform_preserves_invariants() -> None:
    matrix = [
        [2.0, 1.0],
        [0.0, 3.0],
    ]
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]

    transformed = similarity_transform(matrix, basis)

    assert matrix_trace(transformed) == pytest.approx(
        matrix_trace(matrix)
    )

    assert matrix_determinant(transformed) == pytest.approx(
        matrix_determinant(matrix)
    )

    assert matrix_rank(transformed) == matrix_rank(matrix)



def test_rotation_in_two_bases() -> None:
    rotation = [
        [0.0, -1.0],
        [1.0, 0.0],
    ]
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]

    result = similarity_transform(rotation, basis)

    expected = [
        [0.0, 1.0],
        [-1.0, 0.0],
    ]

    for result_row, expected_row in zip(result, expected):
        assert result_row == pytest.approx(expected_row)



def test_projection_in_two_bases() -> None:
    projection = [
        [1.0, 0.0],
        [0.0, 0.0],
    ]
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]

    result = similarity_transform(projection, basis)

    expected = [
        [0.5, 0.5],
        [0.5, 0.5],
    ]

    for result_row, expected_row in zip(result, expected):
        assert result_row == pytest.approx(expected_row)
