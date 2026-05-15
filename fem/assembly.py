"""
Assembly of global sparse FEM matrices.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from fem.element_matrices import local_mass_matrix, local_stiffness_matrix


@dataclass
class FEMModel:
    """Assembled FEM algebraic model."""

    K: csr_matrix
    M: csr_matrix
    dof_map: np.ndarray
    num_dofs: int


def assemble_matrices(nodes: np.ndarray, triangles: np.ndarray, dof_map: np.ndarray) -> tuple[csr_matrix, csr_matrix]:
    """
    Assemble global stiffness and mass matrices for active unknown DOFs.

    Dirichlet boundary nodes have dof_map = -1 and are skipped.
    """
    num_dofs = int(np.max(dof_map)) + 1 if np.any(dof_map >= 0) else 0
    if num_dofs <= 0:
        raise ValueError("No unknown degrees of freedom. Refine the grid or check boundary handling.")

    rows_k: list[int] = []
    cols_k: list[int] = []
    data_k: list[float] = []
    rows_m: list[int] = []
    cols_m: list[int] = []
    data_m: list[float] = []

    for tri in triangles:
        coords = nodes[tri]
        ke = local_stiffness_matrix(coords)
        me = local_mass_matrix(coords)
        local_dofs = dof_map[tri]

        for a_local, a_global in enumerate(local_dofs):
            if a_global < 0:
                continue
            for b_local, b_global in enumerate(local_dofs):
                if b_global < 0:
                    continue
                rows_k.append(int(a_global))
                cols_k.append(int(b_global))
                data_k.append(float(ke[a_local, b_local]))

                rows_m.append(int(a_global))
                cols_m.append(int(b_global))
                data_m.append(float(me[a_local, b_local]))

    K = coo_matrix((data_k, (rows_k, cols_k)), shape=(num_dofs, num_dofs)).tocsr()
    M = coo_matrix((data_m, (rows_m, cols_m)), shape=(num_dofs, num_dofs)).tocsr()
    return K, M


def build_fem_model(nodes: np.ndarray, triangles: np.ndarray, dof_map: np.ndarray) -> FEMModel:
    """Assemble and wrap matrices into a FEMModel dataclass."""
    K, M = assemble_matrices(nodes, triangles, dof_map)
    return FEMModel(K=K, M=M, dof_map=dof_map, num_dofs=K.shape[0])
