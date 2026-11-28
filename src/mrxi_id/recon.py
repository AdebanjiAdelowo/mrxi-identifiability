"""Noise-weighted non-negative Tikhonov reconstruction and error metrics.

    c_hat = argmin_{c >= 0} || W (L c - b) ||^2 + lam || c ||^2,   W = Sigma^{-1/2}.

Solved exactly as NNLS on the stacked system [W L; sqrt(lam) I], reduced by a thin
QR factorisation to an n x n NNLS problem (same minimiser, residual differs by a
constant). Masses are internally expressed in mg for conditioning.
lam is parameterised as alpha * s_max(W L)^2.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

MG = 1e-6  # kg per mg


class TikhonovNNLS:
    def __init__(self, L: np.ndarray, sigma, alpha: float):
        sigma = np.broadcast_to(np.asarray(sigma, float), (L.shape[0],))
        self.w = 1.0 / sigma
        A = (L * self.w[:, None]) * MG  # whitened, columns in mg
        smax = np.linalg.norm(A, 2)
        self.lam = alpha * smax**2
        n = A.shape[1]
        M = np.vstack([A, np.sqrt(self.lam) * np.eye(n)]) if self.lam > 0 else A
        self.Q, self.R = np.linalg.qr(M, mode="reduced")
        self.m = A.shape[0]

    def solve(self, b: np.ndarray) -> np.ndarray:
        bw = b * self.w
        d = self.Q[: self.m].T @ bw
        x, _ = nnls(self.R, d, maxiter=50 * self.R.shape[1])
        return x * MG


def metrics(c_true: np.ndarray, c_hat: np.ndarray, centers: np.ndarray, sources: np.ndarray) -> dict:
    """Mass and localisation errors.

    total_mass_rel: |sum c_hat - sum c| / sum c
    rel_l2: ||c_hat - c|| / ||c||
    Each reconstructed voxel is assigned to its nearest true source (Voronoi);
    loc_err_mm: mean distance of each cell's mass-weighted centroid to its source.
    peak_loc_err_mm: mean distance of each cell's largest-mass voxel to its source.
    total_mass_signed: (sum c_hat - sum c) / sum c.
    src_mass_rel: mean |cell mass - source mass| / source mass.
    cc: Pearson correlation (S22 Eq. 5).
    """
    tot = c_true.sum()
    P = centers[sources]
    d = np.linalg.norm(centers[:, None, :] - P[None], axis=-1)
    cell = np.argmin(d, axis=1)
    loc, peak, mrel = [], [], []
    for j, v in enumerate(sources):
        mask = cell == j
        mj = c_hat[mask].sum()
        mrel.append(abs(mj - c_true[v]) / c_true[v])
        if mj > 0:
            cen = (c_hat[mask, None] * centers[mask]).sum(0) / mj
            loc.append(np.linalg.norm(cen - centers[v]))
            idx = np.flatnonzero(mask)
            peak.append(np.linalg.norm(centers[idx[np.argmax(c_hat[idx])]] - centers[v]))
        else:
            loc.append(np.nan)
            peak.append(np.nan)
    cc = np.corrcoef(c_true, c_hat)[0, 1] if np.std(c_hat) > 0 else 0.0
    return dict(
        total_mass_rel=float(abs(c_hat.sum() - tot) / tot),
        total_mass_signed=float((c_hat.sum() - tot) / tot),
        peak_loc_err_mm=float(np.nanmean(peak) * 1e3) if np.any(np.isfinite(peak)) else float("nan"),
        rel_l2=float(np.linalg.norm(c_hat - c_true) / np.linalg.norm(c_true)),
        loc_err_mm=float(np.nanmean(loc) * 1e3) if np.any(np.isfinite(loc)) else float("nan"),
        src_mass_rel=float(np.mean(mrel)),
        cc=float(cc),
    )
