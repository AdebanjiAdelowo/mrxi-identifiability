"""Voxel grid, excitation-coil layouts and sensor layouts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fields import SpiralCoil, UniformField
from .params import (
    COIL_RADIUS,
    COIL_STANDOFF,
    GRID_SHAPE,
    HOMOGENEOUS_B,
    PCB_THICKNESS,
    SENSOR_DISC_DIAMETER,
    SENSOR_GAP,
    VOXEL_EDGE,
)


@dataclass(frozen=True)
class Grid:
    shape: tuple = GRID_SHAPE
    edge: float = VOXEL_EDGE

    @property
    def half_extent(self) -> np.ndarray:
        return 0.5 * self.edge * np.asarray(self.shape, float)

    @property
    def n_vox(self) -> int:
        return int(np.prod(self.shape))

    def centers(self) -> np.ndarray:
        axes = [(np.arange(n) + 0.5) * self.edge - h for n, h in zip(self.shape, self.half_extent)]
        X, Y, Z = np.meshgrid(*axes, indexing="ij")
        return np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)

    def subpoints(self, q: int):
        """q^3 midpoint-rule points per voxel. Returns (points (V*q^3, 3), owner (V*q^3,))."""
        c = self.centers()
        off1 = ((np.arange(q) + 0.5) / q - 0.5) * self.edge
        O = np.stack(np.meshgrid(off1, off1, off1, indexing="ij"), -1).reshape(-1, 3)
        pts = (c[:, None, :] + O[None]).reshape(-1, 3)
        owner = np.repeat(np.arange(len(c)), len(O))
        return pts, owner


def _face_grid(n: int, w: float, h: float):
    """Regular rows x cols layout of n coils on a w x h face (cols along the longer side)."""
    best = None
    for rows in range(1, n + 1):
        if n % rows:
            continue
        cols = n // rows
        cw, ch = (cols, rows) if w >= h else (rows, cols)
        score = abs(np.log((w / cw) / (h / ch)))
        if best is None or score < best[0]:
            best = (score, cw, ch)
    _, cw, ch = best
    u = ((np.arange(cw) + 0.5) / cw - 0.5) * w
    v = ((np.arange(ch) + 0.5) / ch - 0.5) * h
    U, V = np.meshgrid(u, v, indexing="ij")
    return U.ravel(), V.ravel(), min(w / cw, h / ch)


def coil_layout(n_coils: int, grid: Grid = Grid(), radius: float = COIL_RADIUS):
    """``n_coils`` spiral coils split equally over the -y, +y, -z, +z faces (S22 cuboidal layout).

    Coil radius is capped at 0.45 x the in-face spacing so neighbours do not overlap [ASM].
    ``n_coils`` must be a multiple of 4.
    """
    if n_coils % 4:
        raise ValueError("n_coils must be a multiple of 4")
    per = n_coils // 4
    hx, hy, hz = grid.half_extent
    coils = []
    for sign in (-1, 1):  # y faces: in-plane axes x (width 2hx) and z (height 2hz)
        U, V, sp = _face_grid(per, 2 * hx, 2 * hz)
        r = min(radius, 0.45 * sp)
        for u, v in zip(U, V):
            coils.append(SpiralCoil((u, sign * (hy + COIL_STANDOFF), v), (0, sign, 0), r))
    for sign in (-1, 1):  # z faces: in-plane axes x and y
        U, V, sp = _face_grid(per, 2 * hx, 2 * hy)
        r = min(radius, 0.45 * sp)
        for u, v in zip(U, V):
            coils.append(SpiralCoil((u, v, sign * (hz + COIL_STANDOFF)), (0, 0, sign), r))
    return coils


def homogeneous_layout(directions: str = "z"):
    """Homogeneous magnetisation along each listed axis (W12 304-channel protocol: 1 mT)."""
    unit = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
    return [UniformField(tuple(HOMOGENEOUS_B * np.asarray(unit[d], float))) for d in directions]


@dataclass(frozen=True)
class Sensors:
    positions: np.ndarray  # (S, 3)
    normals: np.ndarray  # (S, 3) unit sensitive axes

    @property
    def n(self) -> int:
        return len(self.positions)


def sensor_plane_height(grid: Grid = Grid(), gap: float = SENSOR_GAP) -> float:
    return grid.half_extent[2] + COIL_STANDOFF + PCB_THICKNESS + gap


def vogel_disc(n: int, diameter: float) -> np.ndarray:
    """n quasi-uniform points in a disc (Vogel sunflower spiral); deterministic."""
    k = np.arange(n) + 0.5
    r = 0.5 * diameter * np.sqrt(k / n)
    th = k * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(th), r * np.sin(th)], 1)


def sensor_layout(
    n_positions: int,
    mode: str = "z",
    grid: Grid = Grid(),
    gap: float = SENSOR_GAP,
    diameter: float = SENSOR_DISC_DIAMETER,
    layer_spacing: float = 0.04,
) -> Sensors:
    """Sensor arrays above the ROI.

    mode "z": single plane of z-axis magnetometers.
    mode "xyz": vector magnetometers (3 channels per position).
    mode "two_layer": z magnetometers on two planes ``layer_spacing`` apart [ASM 4 cm],
      ``n_positions`` per plane.
    Disc diameter and gap follow S22; the in-plane pattern is an assumption.
    """
    xy = vogel_disc(n_positions, diameter)
    z0 = sensor_plane_height(grid, gap)
    P = np.column_stack([xy, np.full(len(xy), z0)])
    ez = np.tile([0.0, 0.0, 1.0], (len(xy), 1))
    if mode == "z":
        return Sensors(P, ez)
    if mode == "xyz":
        pos = np.repeat(P, 3, 0)
        nor = np.tile(np.eye(3), (len(P), 1))
        return Sensors(pos, nor)
    if mode == "two_layer":
        P2 = P + np.array([0, 0, layer_spacing])
        return Sensors(np.vstack([P, P2]), np.vstack([ez, ez]))
    raise ValueError(mode)
