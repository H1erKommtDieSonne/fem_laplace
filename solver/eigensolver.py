"""
Generalized symmetric eigenproblem solver for K U = lambda M U.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh


def solve_eigenproblem(K: csr_matrix, M: csr_matrix, num_eigs: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve K U = lambda M U and return the smallest eigenvalues/eigenvectors.

    Eigenvectors are normalized in the M-inner product: v.T @ M @ v = 1.
    """
    n = K.shape[0]
    if n < 2:
        raise ValueError("The eigenproblem has too few degrees of freedom.")

    k = min(num_eigs, n - 1)

    try:
        # Shift-invert near zero is efficient for the smallest positive eigenvalues.
        eigenvalues, eigenvectors = eigsh(K, k=k, M=M, sigma=0.0, which="LM")
    except Exception:
        # More conservative fallback.
        eigenvalues, eigenvectors = eigsh(K, k=k, M=M, which="SM")

    order = np.argsort(eigenvalues)
    eigenvalues = np.real(eigenvalues[order])
    eigenvectors = np.real(eigenvectors[:, order])

    # Normalize eigenvectors by the mass matrix.
    for j in range(eigenvectors.shape[1]):
        v = eigenvectors[:, j]
        norm_m = np.sqrt(float(v.T @ (M @ v)))
        if norm_m > 0:
            eigenvectors[:, j] = v / norm_m

    return eigenvalues, eigenvectors


def restore_full_vector(dof_vector: np.ndarray, dof_map: np.ndarray) -> np.ndarray:
    """
    Restore nodal values on all original grid nodes.

    Boundary and inactive nodes are set to 0.
    """
    full = np.zeros(dof_map.shape[0], dtype=float)
    active = dof_map >= 0
    full[active] = dof_vector[dof_map[active]]
    return full
