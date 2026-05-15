"""
P1 finite element basis functions on a triangle.
"""
from __future__ import annotations

import numpy as np


def triangle_signed_area(coords: np.ndarray) -> float:
    """
    Signed area of a triangle with coordinates [[x1,y1], [x2,y2], [x3,y3]].
    """
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    x3, y3 = coords[2]
    return 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))


def triangle_area(coords: np.ndarray) -> float:
    """Positive triangle area."""
    return abs(triangle_signed_area(coords))


def shape_gradients(coords: np.ndarray) -> np.ndarray:
    """
    Gradients of the three linear P1 shape functions.

    Returns
    -------
    np.ndarray
        Array of shape (3, 2). Row i is grad(phi_i) = [dphi_i/dx, dphi_i/dy].
    """
    signed_area = triangle_signed_area(coords)
    if abs(signed_area) < 1e-14:
        raise ValueError("Degenerate triangle with nearly zero area")

    x1, y1 = coords[0]
    x2, y2 = coords[1]
    x3, y3 = coords[2]

    # For a signed orientation. This gives correct gradients for either
    # clockwise or counter-clockwise input ordering.
    two_a = 2.0 * signed_area
    b = np.array([y2 - y3, y3 - y1, y1 - y2], dtype=float)
    c = np.array([x3 - x2, x1 - x3, x2 - x1], dtype=float)
    grads = np.column_stack((b, c)) / two_a
    return grads
