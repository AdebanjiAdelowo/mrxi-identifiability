"""Neel/Brownian relaxation and ensemble relaxation curves (W12 Eqs. 4-7, 10-11).

In the linear (low-field) regime the relaxing field of a voxel is proportional to

    S(t) = int P(d) V(d)^2 [1 - exp(-t_mag / tau)] exp(-t / tau) dd,

with P(d) a log-normal core-diameter density (equivalent to W12 Eq. 7 in volume),
V^2 the low-field Langevin weight of the induced moment per particle (m^2 / 3 k_B T
with m = M_p V; the constant cancels after normalisation), and
tau = tau_eff(d, d_h, eta) from W12 Eq. 6. The field dependence of tau during
magnetisation (W12 Eqs. after Eq. 9) is neglected [ASM, low field].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import (
    CORE_MEDIAN_D,
    CORE_SIGMA_LN,
    F_SAMPLE,
    K_ANIS,
    KB,
    SHELL_THICKNESS,
    T_AMP,
    T_DEAD,
    T_KELVIN,
    T_MAG,
    T_REC,
    TAU0,
)


def sphere_volume(d):
    return np.pi / 6.0 * np.asarray(d, float) ** 3


def tau_neel(d_core, K=K_ANIS, T=T_KELVIN, tau0=TAU0):
    """W12 Eq. 4: tau_N = tau0 exp(K V_p / k_B T)."""
    return tau0 * np.exp(np.minimum(K * sphere_volume(d_core) / (KB * T), 700.0))


def tau_brown(d_h, eta, T=T_KELVIN):
    """W12 Eq. 5: tau_B = 3 eta V_h / (k_B T). eta = inf gives an immobilised particle."""
    if np.isinf(eta):
        return np.full_like(np.asarray(d_h, float), np.inf)
    return 3.0 * eta * sphere_volume(d_h) / (KB * T)


def tau_eff(tn, tb):
    """W12 Eq. 6: tau_eff = tau_N tau_B / (tau_N + tau_B)."""
    tn = np.asarray(tn, float)
    tb = np.asarray(tb, float)
    with np.errstate(invalid="ignore"):
        return np.where(np.isinf(tb), tn, tn * tb / (tn + tb))


@dataclass(frozen=True)
class Environment:
    """A relaxation class: carrier viscosity (inf = immobilised) and hydrodynamic size model."""

    name: str
    eta: float
    d_h_fixed: float | None = None  # if set, all particles share this hydrodynamic diameter [ASM]
    shell: float = SHELL_THICKNESS  # otherwise d_h = d_core + 2 shell


def sample_times(t_dead=T_DEAD, t_rec=T_REC, fs=F_SAMPLE) -> np.ndarray:
    """Sample instants after switch-off: dead time, then fs sampling for t_rec (S22)."""
    return t_dead + np.arange(int(round(t_rec * fs))) / fs


def raw_curve(env: Environment, t: np.ndarray, median_d=CORE_MEDIAN_D, sigma_ln=CORE_SIGMA_LN, tau0=TAU0, n_d=600):
    d = np.exp(np.linspace(np.log(median_d) - 5 * sigma_ln, np.log(median_d) + 5 * sigma_ln, n_d))
    lnd = np.log(d)
    P = np.exp(-0.5 * ((lnd - np.log(median_d)) / sigma_ln) ** 2)  # density in ln d
    w = P * sphere_volume(d) ** 2
    w = w / w.sum()
    d_h = np.full_like(d, env.d_h_fixed) if env.d_h_fixed is not None else d + 2 * env.shell
    tau = tau_eff(tau_neel(d, tau0=tau0), tau_brown(d_h, env.eta))
    mag = 1.0 - np.exp(-T_MAG / tau)
    return np.exp(-np.asarray(t)[:, None] / tau[None, :]) @ (w * mag)


def amplitude(curve_fn, t_amp=T_AMP) -> float:
    a, b = curve_fn(np.asarray(t_amp))
    return float(a - b)


def class_curves(envs, reference: Environment, t: np.ndarray | None = None, **kw):
    """Relaxation curves of several environments, normalised to the reference amplitude.

    phi_k(t) = S_k(t) / [S_ref(t1) - S_ref(t2)], so L (calibrated as amplitude per mass)
    times phi_ref reproduces the reference amplitude exactly. Returns (t, Phi (N_t, K)).
    """
    t = sample_times() if t is None else t
    s_ref = raw_curve(reference, np.asarray(T_AMP), **kw)
    norm = s_ref[0] - s_ref[1]
    Phi = np.column_stack([raw_curve(e, t, **kw) / norm for e in envs])
    return t, Phi
