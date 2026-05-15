"""
Structured rectangular grid split into two triangles per rectangle.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class RawStructuredMesh:
    """Unfiltered rectangular triangulation on a containing box."""

    nodes: np.ndarray
    triangles: np.ndarray
    nx: int
    ny: int


def node_id(i: int, j: int, nx: int) -> int:
    """
    Convert rectangular grid indices (i, j) to a global node number.

    There are nx intervals in x, hence nx + 1 nodes per row.
    """
    return j * (nx + 1) + i


def generate_nodes(x_min: float, x_max: float, y_min: float, y_max: float, nx: int, ny: int) -> np.ndarray:
    """Generate nodes on a rectangular tensor-product grid."""
    xs = np.linspace(x_min, x_max, nx + 1)
    ys = np.linspace(y_min, y_max, ny + 1)
    nodes = np.array([[x, y] for y in ys for x in xs], dtype=float)
    return nodes


def generate_triangles(nx: int, ny: int, diagonal: str = "main") -> np.ndarray:
    """
    Split each rectangle into two triangles.

    diagonal="main" uses the same diagonal from bottom-left to top-right.
    """
    triangles: list[list[int]] = []

    for j in range(ny):
        for i in range(nx):
            n00 = node_id(i, j, nx)
            n10 = node_id(i + 1, j, nx)
            n01 = node_id(i, j + 1, nx)
            n11 = node_id(i + 1, j + 1, nx)

            if diagonal == "main":
                triangles.append([n00, n10, n11])
                triangles.append([n00, n11, n01])
            elif diagonal == "anti":
                triangles.append([n00, n10, n01])
                triangles.append([n10, n11, n01])
            else:
                raise ValueError("diagonal must be 'main' or 'anti'")

    return np.array(triangles, dtype=int)


def generate_mesh(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    nx: int,
    ny: int,
    diagonal: str = "main",
) -> RawStructuredMesh:
    """Generate raw structured triangular mesh on the containing rectangle."""
    nodes = generate_nodes(x_min, x_max, y_min, y_max, nx, ny)
    triangles = generate_triangles(nx, ny, diagonal=diagonal)
    return RawStructuredMesh(nodes=nodes, triangles=triangles, nx=nx, ny=ny)
