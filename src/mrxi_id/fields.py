"""Magnetic field primitives: circular current loops, spiral coils and point dipoles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ellipe, ellipk

from .params import COIL_CURRENT, MU0, PCB_THICKNESS, SPIRAL_INNER_FRAC, WIRE_PITCH


def loop_field_local(a: float, current: float, rho: np.ndarray, z: np.ndarray):
    """Field of a circular loop of radius ``a`` in the plane z=0, centred on the axis.

    Exact expressions in complete elliptic integrals (Smythe, Static and Dynamic
    Electricity). Returns (B_rho, B_z) in tesla. ``scipy`` uses parameter m = k^2.
    """
    rho = np.asarray(rho, float)
    z = np.asarray(z, float)
    alpha2 = (a - rho) ** 2 + z**2
    beta2 = (a + rho) ** 2 + z**2
    beta = np.sqrt(beta2)
    m = 1.0 - alpha2 / beta2  # = 4 a rho / beta^2
    K = ellipk(m)
    E = ellipe(m)
    c = MU0 * current / (2 * np.pi)
    bz = c / beta * (K + (a**2 - rho**2 - z**2) / alpha2 * E)
    with np.errstate(divide="ignore", invalid="ignore"):
        brho = c * z / (rho * beta) * (-K + (a**2 + rho**2 + z**2) / alpha2 * E)
    brho = np.where(rho < 1e-12 * max(a, 1.0), 0.0, brho)
    return brho, bz


def _frame(normal: np.ndarray):
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, helper)
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    return np.stack([u, w, n])  # rows: local x, y, z axes


def loop_field(center, normal, a: float, current: float, points: np.ndarray) -> np.ndarray:
    """Field (N, 3) of a loop with arbitrary centre and normal at ``points`` (N, 3)."""
    R = _frame(normal)
    p = (np.asarray(points, float) - np.asarray(center, float)) @ R.T
    rho = np.hypot(p[:, 0], p[:, 1])
    brho, bz = loop_field_local(a, current, rho, p[:, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        cx = np.where(rho > 0, p[:, 0] / rho, 0.0)
        cy = np.where(rho > 0, p[:, 1] / rho, 0.0)
    b_local = np.stack([brho * cx, brho * cy, bz], axis=1)
    return b_local @ R


def biot_savart_loop(center, normal, a, current, points, n_seg=2000):
    """Brute-force Biot-Savart for a polygonal loop; used only to test ``loop_field``."""
    R = _frame(normal)
    phi = np.linspace(0, 2 * np.pi, n_seg + 1)
    ring = np.stack([a * np.cos(phi), a * np.sin(phi), 0 * phi], 1) @ R + np.asarray(center)
    mid = 0.5 * (ring[1:] + ring[:-1])
    dl = ring[1:] - ring[:-1]
    out = np.zeros((len(points), 3))
    for i, r in enumerate(np.asarray(points, float)):
        d = r - mid
        out[i] = MU0 * current / (4 * np.pi) * np.sum(np.cross(dl, d) / np.linalg.norm(d, axis=1)[:, None] ** 3, 0)
    return out


@dataclass(frozen=True)
class SpiralCoil:
    """Double-sided printed spiral coil modelled as concentric circular loops.

    ``center`` is the centre of the PCB face nearest the ROI; ``normal`` points
    away from the ROI. Turns per face follow from the S22 wire pitch; the inner
    radius fraction is an assumption (params.SPIRAL_INNER_FRAC).
    """

    center: tuple
    normal: tuple
    radius: float
    current: float = COIL_CURRENT

    def loop_radii(self) -> np.ndarray:
        r_in = SPIRAL_INNER_FRAC * self.radius
        n = max(1, int(np.floor((self.radius - r_in) / WIRE_PITCH)) + 1)
        return np.linspace(self.radius, r_in, n)

    @property
    def n_turns(self) -> int:
        return 2 * len(self.loop_radii())

    def field(self, points: np.ndarray) -> np.ndarray:
        n = np.asarray(self.normal, float)
        n = n / np.linalg.norm(n)
        c0 = np.asarray(self.center, float)
        B = np.zeros((len(points), 3))
        for layer in (0.0, PCB_THICKNESS):
            c = c0 + layer * n
            for a in self.loop_radii():
                B += loop_field(c, n, a, self.current, points)
        return B


@dataclass(frozen=True)
class UniformField:
    """Homogeneous magnetising field (idealised Helmholtz pair)."""

    b: tuple

    def field(self, points: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.asarray(self.b, float), (len(points), 3)).copy()


def dipole_tensor(r_sensor: np.ndarray, r_source: np.ndarray) -> np.ndarray:
    """G with B(r_s) = G m for a point dipole at r_v; shape (S, V, 3, 3).

    G = mu0/(4 pi) (3 R R^T / |R|^5 - I / |R|^3), R = r_s - r_v  [W12 Eq. 12-13].
    """
    R = np.asarray(r_sensor, float)[:, None, :] - np.asarray(r_source, float)[None, :, :]
    d = np.linalg.norm(R, axis=-1)
    outer = R[..., :, None] * R[..., None, :]
    eye = np.eye(3)
    return MU0 / (4 * np.pi) * (3 * outer / d[..., None, None] ** 5 - eye / d[..., None, None] ** 3)


def projected_dipole_kernel(r_sensor, n_sensor, r_source) -> np.ndarray:
    """K[s, v, :] = n_s^T G(r_s, r_v), shape (S, V, 3); avoids storing the full tensor."""
    R = np.asarray(r_sensor, float)[:, None, :] - np.asarray(r_source, float)[None, :, :]
    d = np.linalg.norm(R, axis=-1)[..., None]
    n = np.asarray(n_sensor, float)[:, None, :]
    nR = np.sum(n * R, axis=-1, keepdims=True)
    return MU0 / (4 * np.pi) * (3 * nR * R / d**5 - n / d**3)


def dipole_field(r_sensor, r_source, m) -> np.ndarray:
    """Field (S, 3) of a single dipole moment m (3,) at r_source (3,)."""
    G = dipole_tensor(np.atleast_2d(r_sensor), np.atleast_2d(r_source))[:, 0]
    return G @ np.asarray(m, float)
