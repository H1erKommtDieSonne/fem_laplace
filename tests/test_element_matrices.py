"""Minimal checks for local FEM matrices."""
from __future__ import annotations

import numpy as np

from fem.basis import triangle_area, shape_gradients
from fem.element_matrices import local_mass_matrix, local_stiffness_matrix


def test_reference_triangle_area():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert np.isclose(triangle_area(coords), 0.5)


def test_gradients_sum_to_zero():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    grads = shape_gradients(coords)
    assert np.allclose(np.sum(grads, axis=0), [0.0, 0.0])


def test_mass_matrix_sum_equals_area():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    M = local_mass_matrix(coords)
    assert np.isclose(np.sum(M), triangle_area(coords))


def test_stiffness_matrix_has_zero_row_sums():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    K = local_stiffness_matrix(coords)
    assert np.allclose(np.sum(K, axis=1), 0.0)
