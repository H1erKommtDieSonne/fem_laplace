"""
Boundary condition helpers.

The base project uses homogeneous Dirichlet conditions by excluding boundary
nodes from the degrees of freedom. This module contains a thin explicit wrapper
so the design remains extendable.
"""
from __future__ import annotations

import numpy as np

from mesh.mesh_utils import build_dof_map, Mesh


def apply_dirichlet_boundary_conditions(mesh: Mesh) -> np.ndarray:
    """
    Return dof_map for homogeneous Dirichlet boundary conditions.

    Boundary nodes and inactive nodes receive -1. Interior active nodes receive
    consecutive unknown numbers.
    """
    return build_dof_map(
        num_nodes=mesh.nodes.shape[0],
        active_nodes=mesh.active_nodes,
        boundary_nodes=mesh.boundary_nodes,
    )
