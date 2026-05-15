"""
Boundary-related helpers.

For the base Dirichlet problem, boundary nodes are extracted from mesh edges that
belong to exactly one triangle in the polygonal active mesh.
"""
from __future__ import annotations

import numpy as np


def extract_boundary_edges(triangles: np.ndarray) -> np.ndarray:
    """
    Return all edges that occur in only one triangle.

    Parameters
    ----------
    triangles:
        Integer array of shape (n_triangles, 3).

    Returns
    -------
    np.ndarray
        Integer array of shape (n_boundary_edges, 2).
    """
    edge_count: dict[tuple[int, int], int] = {}

    for tri in triangles:
        edges = ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
        for a, b in edges:
            edge = tuple(sorted((int(a), int(b))))
            edge_count[edge] = edge_count.get(edge, 0) + 1

    boundary_edges = [edge for edge, count in edge_count.items() if count == 1]
    return np.array(boundary_edges, dtype=int)


def extract_boundary_nodes(triangles: np.ndarray) -> np.ndarray:
    """Return sorted unique node indices lying on boundary edges."""
    boundary_edges = extract_boundary_edges(triangles)
    if boundary_edges.size == 0:
        return np.array([], dtype=int)
    return np.unique(boundary_edges.ravel())
