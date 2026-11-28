"""Random single-voxel-source phantoms in the S22 style (filled 1.2 cm cubes)."""

from __future__ import annotations

import numpy as np

from .geometry import Grid
from .params import CUBE_FE_MASS


def random_phantom(seed: int, grid: Grid = Grid(), n_min=1, n_max=4, min_sep_vox=2.0, mass_range=(0.5, 1.5)):
    """Phantom with n_min..n_max filled voxels at least ``min_sep_vox`` voxel edges apart.

    Masses are U(mass_range) x 6.37 mg [ASM; S22 cube mass as scale].
    Returns (c (V,) kg, source voxel indices).
    """
    rng = np.random.default_rng(seed)
    centers = grid.centers()
    n_src = int(rng.integers(n_min, n_max + 1))
    chosen: list[int] = []
    while len(chosen) < n_src:
        v = int(rng.integers(grid.n_vox))
        if all(np.linalg.norm(centers[v] - centers[u]) >= min_sep_vox * grid.edge - 1e-12 for u in chosen):
            chosen.append(v)
    c = np.zeros(grid.n_vox)
    c[chosen] = rng.uniform(*mass_range, size=n_src) * CUBE_FE_MASS
    return c, np.array(chosen)
