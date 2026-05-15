"""
Functions that define computational domains Omega.

Each domain is represented by a predicate inside(x, y) -> bool.
For array inputs, functions return NumPy boolean arrays.
"""
from __future__ import annotations

from typing import Callable
import numpy as np

DomainFunction = Callable[[np.ndarray | float, np.ndarray | float], np.ndarray | bool]


def circle(x, y, radius: float = 1.0, center: tuple[float, float] = (0.0, 0.0)):
    """Unit disk by default: (x-cx)^2 + (y-cy)^2 <= radius^2."""
    cx, cy = center
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    return (x_arr - cx) ** 2 + (y_arr - cy) ** 2 <= radius**2


def ellipse(
    x,
    y,
    a: float = 1.0,
    b: float = 0.65,
    center: tuple[float, float] = (0.0, 0.0),
):
    """Ellipse: ((x-cx)/a)^2 + ((y-cy)/b)^2 <= 1."""
    cx, cy = center
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    return ((x_arr - cx) / a) ** 2 + ((y_arr - cy) / b) ** 2 <= 1.0


def wavy(x, y, base_radius: float = 0.85, amplitude: float = 0.16, waves: int = 5):
    """
    Smooth irregular domain in polar coordinates.

    Boundary radius:
        R(theta) = base_radius * (1 + amplitude*cos(waves*theta)).
    """
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    theta = np.arctan2(y_arr, x_arr)
    r = np.sqrt(x_arr**2 + y_arr**2)
    boundary_r = base_radius * (1.0 + amplitude * np.cos(waves * theta))
    return r <= boundary_r


def star(x, y, base_radius: float = 0.78, amplitude: float = 0.22, rays: int = 7):
    """
    Star-like irregular domain in polar coordinates.

    This is slightly sharper than wavy(), but still convenient for the base project.
    """
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    theta = np.arctan2(y_arr, x_arr)
    r = np.sqrt(x_arr**2 + y_arr**2)
    boundary_r = base_radius * (1.0 + amplitude * np.cos(rays * theta))
    return r <= boundary_r


DOMAINS: dict[str, DomainFunction] = {
    "circle": circle,
    "ellipse": ellipse,
    "wavy": wavy,
    "star": star,
}


def get_domain(name: str) -> DomainFunction:
    """Return a domain predicate by name."""
    try:
        return DOMAINS[name]
    except KeyError as exc:
        available = ", ".join(sorted(DOMAINS))
        raise ValueError(f"Unknown domain '{name}'. Available domains: {available}") from exc
