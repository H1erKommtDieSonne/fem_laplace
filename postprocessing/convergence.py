"""
Convergence study by mesh refinement.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from geometry.domains import DomainFunction
from mesh.structured_mesh import generate_mesh
from mesh.mesh_utils import create_active_mesh
from fem.boundary_conditions import apply_dirichlet_boundary_conditions
from fem.assembly import build_fem_model
from solver.eigensolver import solve_eigenproblem


@dataclass
class ConvergenceRow:
    nx: int
    ny: int
    h: float
    num_triangles: int
    num_dofs: int
    lambda_1: float
    lambda_2: float


def solve_once_for_convergence(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    nx: int,
    ny: int,
    inside: DomainFunction,
    num_eigs: int = 2,
) -> ConvergenceRow:
    raw_mesh = generate_mesh(x_min, x_max, y_min, y_max, nx, ny)
    mesh = create_active_mesh(raw_mesh.nodes, raw_mesh.triangles, inside)
    dof_map = apply_dirichlet_boundary_conditions(mesh)
    model = build_fem_model(mesh.nodes, mesh.triangles, dof_map)
    eigenvalues, _ = solve_eigenproblem(model.K, model.M, num_eigs=num_eigs)

    h = max((x_max - x_min) / nx, (y_max - y_min) / ny)
    return ConvergenceRow(
        nx=nx,
        ny=ny,
        h=h,
        num_triangles=int(mesh.triangles.shape[0]),
        num_dofs=int(model.num_dofs),
        lambda_1=float(eigenvalues[0]),
        lambda_2=float(eigenvalues[1]) if eigenvalues.size > 1 else np.nan,
    )


def run_convergence_study(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    grid_sizes: tuple[int, ...],
    inside: DomainFunction,
) -> pd.DataFrame:
    """Return a DataFrame with first eigenvalues for several grid sizes."""
    rows = []
    for n in grid_sizes:
        row = solve_once_for_convergence(
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            nx=n,
            ny=n,
            inside=inside,
            num_eigs=2,
        )
        rows.append(row.__dict__)
    return pd.DataFrame(rows)
