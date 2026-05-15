"""
Visualization of mesh and eigenmodes.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from mesh.mesh_utils import Mesh


def _triangulation(mesh: Mesh) -> mtri.Triangulation:
    return mtri.Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.triangles)


def plot_mesh(mesh: Mesh, title: str = "Active triangular mesh", save_path: str | Path | None = None, show: bool = True):
    """Plot active triangulation and highlight boundary nodes."""
    fig, ax = plt.subplots(figsize=(7, 7))
    tri = _triangulation(mesh)
    ax.triplot(tri, linewidth=0.45)

    if mesh.boundary_nodes.size > 0:
        b = mesh.boundary_nodes
        ax.scatter(mesh.nodes[b, 0], mesh.nodes[b, 1], s=8, label="boundary nodes")
        ax.legend(loc="best")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.grid(True, linewidth=0.3)

    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, ax


def plot_mode(
    mesh: Mesh,
    values: np.ndarray,
    eigenvalue: float,
    mode_number: int,
    save_path: str | Path | None = None,
    show: bool = True,
):
    """Plot one eigenfunction as a filled contour over active triangles."""
    fig, ax = plt.subplots(figsize=(7, 6))
    tri = _triangulation(mesh)

    contour = ax.tricontourf(tri, values, levels=30)
    ax.triplot(tri, linewidth=0.2, alpha=0.45)
    fig.colorbar(contour, ax=ax, label="u")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Mode {mode_number}: lambda = {eigenvalue:.8g}")

    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, ax


def plot_modes(
    mesh: Mesh,
    full_mode_vectors: list[np.ndarray],
    eigenvalues: np.ndarray,
    modes_to_plot: tuple[int, ...] = (0, 1),
    results_dir: str | Path | None = None,
    show: bool = True,
):
    """Plot selected eigenmodes."""
    for mode_idx in modes_to_plot:
        save_path = None
        if results_dir is not None:
            save_path = Path(results_dir) / f"mode_{mode_idx + 1}.png"
        plot_mode(
            mesh=mesh,
            values=full_mode_vectors[mode_idx],
            eigenvalue=float(eigenvalues[mode_idx]),
            mode_number=mode_idx + 1,
            save_path=save_path,
            show=show,
        )
