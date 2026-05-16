"""
Configuration for the FEM Laplace eigenvalue project.

Change the parameters here, then run:
    python main.py

The default setup solves
    -Delta u = lambda u in Omega,
    u = 0 on boundary(Omega)
using linear triangular P1 finite elements.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    # Rectangle containing the whole computational domain.
    x_min: float = -1.2
    x_max: float = 1.2
    y_min: float = -1.2
    y_max: float = 1.2

    # Number of rectangular subdivisions in x and y.
    # Each rectangle is split into 2 triangles.
    nx: int = 55
    ny: int = 55

    # Available domains: "circle", "ellipse", "wavy", "star"
    domain_name: str = "wavy"

    # Number of eigenpairs requested.
    # Нужно минимум 4, чтобы построить 3-ю и 4-ю собственные функции.
    num_eigs: int = 4

    # Boundary condition. Current implemented base option: "dirichlet".
    boundary_condition: str = "dirichlet"

    # Which eigenmodes should be shown on plots.
    #
    # Индексация начинается с нуля:
    # 0 -> первая собственная функция
    # 1 -> вторая собственная функция
    # 2 -> третья собственная функция
    # 3 -> четвертая собственная функция
    #
    # Сейчас строим все четыре:
    modes_to_plot: tuple[int, ...] = (0, 1, 2, 3)

    # Если хочешь строить только 3-ю и 4-ю функции,
    # используй вместо строки выше:
    # modes_to_plot: tuple[int, ...] = (2, 3)

    # Whether to save plots into results/.
    save_figures: bool = True

    # Whether to show matplotlib windows.
    # In Spyder this can be True. In headless environments use False.
    show_figures: bool = True

    # Convergence study grid sizes.
    convergence_grid_sizes: tuple[int, ...] = (20, 30, 40, 55)

    # Output directory.
    results_dir: Path = Path("results")


CONFIG = Config()