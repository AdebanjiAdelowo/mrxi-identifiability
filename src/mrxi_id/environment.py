"""Two-environment (bilinear) extension.

Time-resolved data on channel (a, s) after switch-off:

    D[(a,s), t] = sum_v L[(a,s), v] c_v [beta_v phi_1(t) + (1 - beta_v) phi_2(t)] + o_(a,s) + e,

with c_v the Fe mass, beta_v the fraction in environment 1, phi_k the normalised class
curves (relaxation.class_curves), o an unknown SQUID offset per channel (W12 Eq. 17)
and e ~ N(0, sigma_t^2) iid per sample. This is bilinear in (c, beta); with
k_v1 = c_v beta_v, k_v2 = c_v (1 - beta_v) (W12 Eq. 18-20 per voxel) it is linear in k.

Offsets are profiled out exactly by projecting each channel's time series onto the
complement of the constant vector. With P Phi = Q R (thin QR, Q: N_t x 2), Q^T D is a
sufficient statistic with iid N(0, sigma_t^2) noise, and

    y = (L kron R) vec(k) + e',     vec(k)[2 v + j] = k_vj.

Consequently the singular values of the whitened Jacobian are the products
s_i(L) s_j(R) / sigma_t (Kronecker property): environment modes are the mass modes of L
scaled by the second singular value of the offset-projected class-curve matrix.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def reduce_time(Phi: np.ndarray, offset: bool = True):
    P = Phi - Phi.mean(0, keepdims=True) if offset else Phi
    Q, R = np.linalg.qr(P, mode="reduced")
    sv = np.linalg.svd(R, compute_uv=False)
    a, b = P[:, 0], P[:, 1]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return Q, R, sv, cos


def joint_operator(L: np.ndarray, R: np.ndarray) -> np.ndarray:
    return np.kron(L, R)


def joint_singular_values(sv_L: np.ndarray, sv_R: np.ndarray) -> np.ndarray:
    return np.sort(np.outer(sv_L, sv_R).ravel())[::-1]


def to_k(c: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.column_stack([c * beta, c * (1 - beta)]).ravel()


def from_k(k: np.ndarray):
    k = k.reshape(-1, 2)
    c = k.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.where(c > 0, k[:, 0] / c, np.nan)
    return c, beta


def crlb_known_support(L: np.ndarray, R: np.ndarray, sigma_t: float, support, c, beta):
    """Cramer-Rao standard deviations of (c_v, beta_v) for sources at known voxels.

    All other k on the support, and all channel offsets, are nuisance parameters
    (profiled). Returns (std_c (n,), std_beta (n,)); inf if the Fisher matrix is singular.
    """
    support = np.asarray(support)
    J = joint_operator(L[:, support], R) / sigma_t
    F = J.T @ J
    try:
        Ck = np.linalg.inv(F)
        if not np.all(np.isfinite(Ck)) or np.linalg.cond(F) > 1e15:
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        n = len(support)
        return np.full(n, np.inf), np.full(n, np.inf)
    std_c, std_b = [], []
    for i in range(len(support)):
        ci, bi = c[i], beta[i]
        kA, kB = ci * bi, ci * (1 - bi)
        blk = Ck[2 * i : 2 * i + 2, 2 * i : 2 * i + 2]
        gc = np.array([1.0, 1.0])
        gb = np.array([kB, -kA]) / ci**2
        std_c.append(np.sqrt(gc @ blk @ gc))
        std_b.append(np.sqrt(gb @ blk @ gb))
    return np.array(std_c), np.array(std_b)


def simulate_reduced(L_data: np.ndarray, R: np.ndarray, k: np.ndarray, sigma_t: float, rng) -> np.ndarray:
    y = joint_operator(L_data, R) @ k
    return y + sigma_t * rng.standard_normal(y.shape)


def estimate_known_support(L: np.ndarray, R: np.ndarray, y: np.ndarray, support, sigma_t: float):
    """Non-negative least squares for k on a known support; returns (c, beta) per source."""
    J = joint_operator(L[:, np.asarray(support)], R) / sigma_t
    scale = np.linalg.norm(J, axis=0)
    scale[scale == 0] = 1.0
    x, _ = nnls(J / scale, y / sigma_t, maxiter=100 * J.shape[1])
    return from_k(x / scale)
