
import pytest

from sparse_vs_dense.change_of_basis import (
    change_of_basis_matrix,
    coordinates_to_standard,
    standard_to_coordinates,
)


def test_change_of_basis_matrix_canonical_basis():
    basis = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    assert change_of_basis_matrix(basis) == [
        [1.0, 0.0],
        [0.0, 1.0],
    ]


def test_change_of_basis_matrix_custom_basis():
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]

    assert change_of_basis_matrix(basis) == [
        [1.0, 1.0],
        [1.0, -1.0],
    ]


def test_change_of_basis_matrix_three_dimensions():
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


def test_change_of_basis_matrix_empty_basis():
    with pytest.raises(ValueError):
        change_of_basis_matrix([])


def test_change_of_basis_matrix_inconsistent_dimensions():
    with pytest.raises(ValueError):
        change_of_basis_matrix([[1.0, 0.0], [1.0]])


def test_change_of_basis_matrix_not_square():
    with pytest.raises(ValueError):
        change_of_basis_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
def test_coordinates_to_standard_custom_basis():
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]

    coordinates = [2.5, 0.5]

    result = coordinates_to_standard(basis, coordinates)

    assert result == [3.0, 2.0]


def test_coordinates_to_standard_canonical_basis():
    basis = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    coordinates = [3.0, 2.0]

    assert coordinates_to_standard(basis, coordinates) == [
        3.0,
        2.0,
    ]


def test_coordinates_to_standard_three_dimensions():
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


def test_coordinates_to_standard_dimension_mismatch():
    basis = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    with pytest.raises(ValueError):
        coordinates_to_standard(basis, [1.0, 2.0, 3.0])
def test_standard_to_coordinates_custom_basis():
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]

    result = standard_to_coordinates(basis, [3.0, 2.0])

    assert result == pytest.approx([2.5, 0.5])


def test_standard_to_coordinates_canonical_basis():
    basis = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    result = standard_to_coordinates(basis, [3.0, 2.0])

    assert result == pytest.approx([3.0, 2.0])


def test_standard_to_coordinates_three_dimensions():
    basis = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]

    result = standard_to_coordinates(basis, [2.0, 3.0, 4.0])

    assert result == pytest.approx([2.0, 3.0, 4.0])


def test_standard_to_coordinates_dimension_mismatch():
    basis = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    with pytest.raises(ValueError):
        standard_to_coordinates(basis, [1.0, 2.0, 3.0])


def test_standard_to_coordinates_singular_basis():
    basis = [
        [1.0, 2.0],
        [2.0, 4.0],
    ]

    with pytest.raises(ValueError, match="singular"):
        standard_to_coordinates(basis, [3.0, 6.0])


def test_coordinate_conversion_round_trip():
    basis = [
        [1.0, 1.0],
        [1.0, -1.0],
    ]
    original_coordinates = [2.5, 0.5]

    standard = coordinates_to_standard(basis, original_coordinates)
    result = standard_to_coordinates(basis, standard)

    assert result == pytest.approx(original_coordinates)


def test_coordinate_conversion_does_not_modify_inputs():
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
