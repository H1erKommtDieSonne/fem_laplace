"""
Local matrices for linear triangular P1 finite elements.
"""
from __future__ import annotations

import numpy as np

from fem.basis import triangle_area, shape_gradients


def local_stiffness_matrix(coords: np.ndarray) -> np.ndarray:
    """
    Element stiffness matrix for -Delta with P1 basis.

    K_ij^e = integral_T grad(phi_i) dot grad(phi_j) dx.
    """
    area = triangle_area(coords)
    grads = shape_gradients(coords)
    return area * (grads @ grads.T)


def local_mass_matrix(coords: np.ndarray) -> np.ndarray:
    """
    Consistent element mass matrix for P1 basis.

    M^e = area / 12 * [[2,1,1], [1,2,1], [1,1,2]].
    """
    area = triangle_area(coords)
    return (area / 12.0) * np.array(
        [[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]],
        dtype=float,
    )
