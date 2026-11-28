"""Singular-value identifiability of the linear model b = L c + e, e ~ N(0, sigma^2 I).

With L = U S V^T, the data component along u_i carries s_i <v_i, c> plus unit-variance
noise after whitening by sigma. A mass pattern of Euclidean size delta along v_i is
detectable when s_i * delta / sigma >= 1. Hence

    effective rank r_eff(sigma, delta) = #{ i : s_i * delta / sigma >= 1 },
    smallest resolvable mass in mode i:  delta_i = sigma / s_i.
"""

from __future__ import annotations

import numpy as np


def singular_values(L: np.ndarray) -> np.ndarray:
    return np.linalg.svd(L, compute_uv=False)


def effective_rank(sv: np.ndarray, sigma: float, delta: float, threshold: float = 1.0) -> int:
    return int(np.sum(np.asarray(sv) * delta / sigma >= threshold))


def mode_mass_resolution(sv: np.ndarray, sigma: float) -> np.ndarray:
    return sigma / np.asarray(sv)
