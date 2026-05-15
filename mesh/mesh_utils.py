"""
Utilities for filtering the raw structured mesh by a geometric domain and
constructing finite element degrees of freedom.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

from geometry.boundary import extract_boundary_edges, extract_boundary_nodes


@dataclass
class Mesh:
    """
    Active computational mesh.

    nodes:
        Coordinates of all original grid nodes, shape (N, 2).
    triangles:
        Active triangles, shape (T, 3), using global node indices.
    boundary_nodes:
        Active mesh nodes on the polygonal boundary.
    active_nodes:
        All node indices used by active triangles.
    boundary_edges:
        Active boundary edges.
    """

    nodes: np.ndarray
    triangles: np.ndarray
    boundary_nodes: np.ndarray
    active_nodes: np.ndarray
    boundary_edges: np.ndarray


InsideFunction = Callable[[np.ndarray, np.ndarray], np.ndarray]


def filter_triangles_strict(nodes: np.ndarray, triangles: np.ndarray, inside: InsideFunction) -> np.ndarray:
    """
    Keep only triangles whose three vertices lie inside the domain.

    This is simple and robust for the first version. The resulting boundary is a
    polygonal approximation of the real curved boundary.
    """
    tri_nodes = nodes[triangles]
    x = tri_nodes[:, :, 0]
    y = tri_nodes[:, :, 1]
    inside_vertices = inside(x, y)
    mask = np.all(inside_vertices, axis=1)
    return triangles[mask]


def active_nodes_from_triangles(triangles: np.ndarray) -> np.ndarray:
    """Return sorted unique node indices used by triangles."""
    if triangles.size == 0:
        return np.array([], dtype=int)
    return np.unique(triangles.ravel())


def build_dof_map(num_nodes: int, active_nodes: np.ndarray, boundary_nodes: np.ndarray) -> np.ndarray:
    """
    Build a map from global node index to unknown number.

    dof_map[node] = -1 means that the node is not an unknown. For Dirichlet
    conditions this includes all boundary nodes and inactive nodes.
    """
    dof_map = -np.ones(num_nodes, dtype=int)
    boundary_set = set(map(int, boundary_nodes))
    counter = 0

    for node in active_nodes:
        node_int = int(node)
        if node_int not in boundary_set:
            dof_map[node_int] = counter
            counter += 1

    return dof_map


def create_active_mesh(nodes: np.ndarray, triangles: np.ndarray, inside: InsideFunction) -> Mesh:
    """
    Filter a raw triangulation by a domain and compute active/boundary nodes.
    """
    active_triangles = filter_triangles_strict(nodes, triangles, inside)
    if active_triangles.size == 0:
        raise ValueError("No triangles remain after filtering. Check domain or bounding box.")

    boundary_edges = extract_boundary_edges(active_triangles)
    boundary_nodes = extract_boundary_nodes(active_triangles)
    active_nodes = active_nodes_from_triangles(active_triangles)

    return Mesh(
        nodes=nodes,
        triangles=active_triangles,
        boundary_nodes=boundary_nodes,
        active_nodes=active_nodes,
        boundary_edges=boundary_edges,
    )
