"""
Main script for the FEM Laplace eigenvalue project.

Run from the project directory:
    python main.py

In Spyder:
    1. Open this file.
    2. Set the working directory to the project folder.
    3. Run the file.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from config import CONFIG
from geometry.domains import get_domain
from mesh.structured_mesh import generate_mesh
from mesh.mesh_utils import create_active_mesh
from fem.boundary_conditions import apply_dirichlet_boundary_conditions
from fem.assembly import build_fem_model
from solver.eigensolver import restore_full_vector, solve_eigenproblem
from postprocessing.visualization import plot_mesh, plot_modes
from postprocessing.convergence import run_convergence_study


def run_main():
    cfg = CONFIG
    results_dir = Path(cfg.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    inside = get_domain(cfg.domain_name)

    print("=== FEM Laplace eigenvalue problem ===")
    print(f"Domain: {cfg.domain_name}")
    print(f"Grid: nx = {cfg.nx}, ny = {cfg.ny}")

    raw_mesh = generate_mesh(
        x_min=cfg.x_min,
        x_max=cfg.x_max,
        y_min=cfg.y_min,
        y_max=cfg.y_max,
        nx=cfg.nx,
        ny=cfg.ny,
    )
    mesh = create_active_mesh(raw_mesh.nodes, raw_mesh.triangles, inside)

    dof_map = apply_dirichlet_boundary_conditions(mesh)
    model = build_fem_model(mesh.nodes, mesh.triangles, dof_map)

    print(f"Active nodes: {mesh.active_nodes.size}")
    print(f"Boundary nodes: {mesh.boundary_nodes.size}")
    print(f"Active triangles: {mesh.triangles.shape[0]}")
    print(f"Unknown DOFs: {model.num_dofs}")

    eigenvalues, eigenvectors = solve_eigenproblem(model.K, model.M, num_eigs=cfg.num_eigs)

    print("\nEigenvalues:")
    for i, lam in enumerate(eigenvalues, start=1):
        print(f"  lambda_{i} = {lam:.10f}")

    full_modes = [restore_full_vector(eigenvectors[:, i], dof_map) for i in range(eigenvectors.shape[1])]

    if cfg.save_figures:
        mesh_path = results_dir / "mesh.png"
    else:
        mesh_path = None

    plot_mesh(
        mesh,
        title=f"Active mesh: {cfg.domain_name}, nx={cfg.nx}, ny={cfg.ny}",
        save_path=mesh_path,
        show=cfg.show_figures,
    )

    plot_modes(
        mesh=mesh,
        full_mode_vectors=full_modes,
        eigenvalues=eigenvalues,
        modes_to_plot=cfg.modes_to_plot,
        results_dir=results_dir if cfg.save_figures else None,
        show=cfg.show_figures,
    )

    print("\nRunning convergence study...")
    convergence = run_convergence_study(
        x_min=cfg.x_min,
        x_max=cfg.x_max,
        y_min=cfg.y_min,
        y_max=cfg.y_max,
        grid_sizes=cfg.convergence_grid_sizes,
        inside=inside,
    )
    print(convergence.to_string(index=False))

    convergence_path = results_dir / "convergence.csv"
    convergence.to_csv(convergence_path, index=False)
    print(f"\nSaved convergence table to: {convergence_path}")

    return {
        "mesh": mesh,
        "model": model,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "full_modes": full_modes,
        "convergence": convergence,
    }


if __name__ == "__main__":
    run_main()
