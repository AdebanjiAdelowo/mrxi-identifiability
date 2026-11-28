import numpy as np
import pytest

from mrxi_id.fields import (
    SpiralCoil,
    UniformField,
    biot_savart_loop,
    dipole_field,
    dipole_tensor,
    loop_field,
    projected_dipole_kernel,
)
from mrxi_id.forward import system_matrix
from mrxi_id.geometry import Grid, Sensors, coil_layout, sensor_layout
from mrxi_id.params import CHI_R, MU0


def test_dipole_on_axis_matches_w12_eq14():
    # W12 Eq. 14: B_z = mu0 m_z / (2 pi |z - z'|^3) on the moment axis
    m, z = 3e-6, 0.07
    B = dipole_field([[0, 0, z]], [0, 0, 0], [0, 0, m])[0]
    assert B[2] == pytest.approx(MU0 * m / (2 * np.pi * z**3), rel=1e-12)
    assert abs(B[0]) < 1e-30 and abs(B[1]) < 1e-30


def test_dipole_equatorial_and_divergence_free():
    m, r = 2e-6, 0.05
    B = dipole_field([[r, 0, 0]], [0, 0, 0], [0, 0, m])[0]
    assert B[2] == pytest.approx(-MU0 * m / (4 * np.pi * r**3), rel=1e-12)
    # numerical divergence of a dipole field is zero away from the source
    p, h = np.array([0.03, -0.02, 0.04]), 1e-6
    div = 0.0
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        div += (dipole_field([p + e], [0, 0, 0], [1e-6, 2e-6, -1e-6])[0][i] - dipole_field([p - e], [0, 0, 0], [1e-6, 2e-6, -1e-6])[0][i]) / (2 * h)
    scale = np.linalg.norm(dipole_field([p], [0, 0, 0], [1e-6, 2e-6, -1e-6])[0]) / np.linalg.norm(p)
    assert abs(div) < 1e-6 * scale


def test_projected_kernel_equals_tensor_projection():
    rng = np.random.default_rng(0)
    rs, rv = rng.normal(size=(5, 3)) + [0, 0, 1], rng.normal(size=(7, 3)) * 0.1
    n = rng.normal(size=(5, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    K1 = projected_dipole_kernel(rs, n, rv)
    K2 = np.einsum("si,svij->svj", n, dipole_tensor(rs, rv))
    np.testing.assert_allclose(K1, K2, rtol=1e-12)


def test_loop_on_axis_analytic():
    a, I = 0.01, 2.0
    z = np.array([0.0, 0.005, 0.02, 0.1])
    B = loop_field([0, 0, 0], [0, 0, 1], a, I, np.column_stack([0 * z, 0 * z, z]))
    np.testing.assert_allclose(B[:, 2], MU0 * I * a**2 / (2 * (a**2 + z**2) ** 1.5), rtol=1e-10)
    np.testing.assert_allclose(B[:, :2], 0, atol=1e-20)


def test_loop_matches_biot_savart_off_axis_arbitrary_orientation():
    rng = np.random.default_rng(1)
    pts = rng.uniform(-0.03, 0.03, size=(6, 3)) + [0.0, 0.0, 0.02]
    c, n = [0.004, -0.002, 0.001], [0.3, -0.5, 0.8]
    B1 = loop_field(c, n, 0.01, 1.0, pts)
    B2 = biot_savart_loop(c, n, 0.01, 1.0, pts, n_seg=4000)
    np.testing.assert_allclose(B1, B2, rtol=2e-4, atol=1e-12)


def test_loop_far_field_is_dipole():
    a, I = 0.01, 1.0
    m = I * np.pi * a**2
    p = np.array([[0.3, 0.2, 0.5]])
    B_loop = loop_field([0, 0, 0], [0, 0, 1], a, I, p)[0]
    B_dip = dipole_field(p, [0, 0, 0], [0, 0, m])[0]
    np.testing.assert_allclose(B_loop, B_dip, rtol=1e-3)


def test_forward_single_voxel_single_coil_single_sensor_by_hand():
    grid = Grid(shape=(1, 1, 1), edge=0.01)
    coil = SpiralCoil((0.0, 0.0, -0.02), (0, 0, -1), 0.01)
    s = Sensors(np.array([[0.01, 0.0, 0.08]]), np.array([[0.0, 0.0, 1.0]]))
    L = system_matrix([coil], s, grid)
    Bc = coil.field(np.zeros((1, 3)))[0]
    m = CHI_R * Bc  # moment per kg at the voxel
    expected = dipole_field(s.positions, [0, 0, 0], m)[0] @ s.normals[0]
    assert L.shape == (1, 1)
    assert L[0, 0] == pytest.approx(expected, rel=1e-12)


def test_uniform_field_and_quadrature_converge_to_point_model():
    # for a small voxel far from the sensor, q^3 quadrature equals the point model
    grid = Grid(shape=(1, 1, 1), edge=1e-4)
    s = sensor_layout(4, grid=grid)
    L1 = system_matrix([UniformField((0, 0, 1e-3))], s, grid)
    L3 = system_matrix([UniformField((0, 0, 1e-3))], s, grid, quad=3)
    np.testing.assert_allclose(L1, L3, rtol=1e-6)


def test_coil_layout_counts_and_faces():
    coils = coil_layout(32)
    assert len(coils) == 32
    normals = np.array([c.normal for c in coils])
    for face in ([0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]):
        assert np.sum(np.all(normals == face, axis=1)) == 8
    with pytest.raises(ValueError):
        coil_layout(6)
