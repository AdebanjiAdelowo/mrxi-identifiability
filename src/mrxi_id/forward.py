"""Linear MRXI forward model b = L c (fixed relaxation behaviour).

For activation a (one coil, or one homogeneous field), voxel v with Fe mass c_v and
sensor s with position r_s and sensitive axis n_s:

    m_v^a  = chi_r * c_v * B_a(r_v)                       (linear magnetisation regime)
    b_{a,s} = sum_v n_s^T G(r_s, r_v) m_v^a              (W12 Eq. 12-13)
    L[(a,s), v] = chi_r * n_s^T G(r_s, r_v) B_a(r_v)

chi_r is the relaxation-amplitude moment per unit mass per unit magnetising field
(params.CHI_R). Rows are ordered activation-major, as in S22 Eq. (2).
With ``quad > 1`` each voxel is integrated by a q^3 midpoint rule (uniform mass
inside the voxel); used to generate data with a finer model than the reconstruction.
"""

from __future__ import annotations

import numpy as np

from .fields import projected_dipole_kernel
from .geometry import Grid, Sensors
from .params import CHI_R


def system_matrix(activations, sensors: Sensors, grid: Grid = Grid(), quad: int = 1, chi_r: float = CHI_R):
    if quad == 1:
        pts, owner = grid.centers(), np.arange(grid.n_vox)
    else:
        pts, owner = grid.subpoints(quad)
    w = 1.0 / (quad**3)
    nG = projected_dipole_kernel(sensors.positions, sensors.normals, pts)  # (S, P, 3)
    blocks = []
    for act in activations:
        Ba = act.field(pts)  # (P, 3)
        rows = chi_r * w * np.einsum("spj,pj->sp", nG, Ba)  # (S, P)
        if quad > 1:
            rows = np.add.reduceat(rows, np.searchsorted(owner, np.arange(grid.n_vox)), axis=1)
        blocks.append(rows)
    return np.vstack(blocks)
