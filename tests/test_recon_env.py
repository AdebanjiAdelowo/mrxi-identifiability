import math

import numpy as np
import pytest

from mrxi_id import environment as env
from mrxi_id import params
from mrxi_id.forward import system_matrix
from mrxi_id.geometry import Grid, coil_layout, sensor_layout
from mrxi_id.identifiability import effective_rank
from mrxi_id.phantoms import random_phantom
from mrxi_id.recon import TikhonovNNLS, metrics
from mrxi_id.relaxation import Environment, class_curves, tau_brown, tau_eff, tau_neel

SMALL = Grid(shape=(4, 4, 2), edge=0.012)


@pytest.fixture(scope="module")
def small_L():
    return system_matrix(coil_layout(16, SMALL), sensor_layout(36, grid=SMALL), SMALL)


def test_noise_free_reconstruction_recovers_phantom(small_L):
    # well-posed small case (32 unknowns, 576 data), noise-free, tiny regularisation
    centers = SMALL.centers()
    for seed in range(3):
        c, src = random_phantom(seed, SMALL)
        b = small_L @ c
        c_hat = TikhonovNNLS(small_L, 1e-12, alpha=1e-16).solve(b)
        np.testing.assert_allclose(c_hat, c, atol=1e-6 * c.max())
        m = metrics(c, c_hat, centers, src)
        assert m["total_mass_rel"] < 1e-6 and m["loc_err_mm"] < 1e-3


def test_regularised_solution_is_nonnegative(small_L):
    c, _ = random_phantom(7, SMALL)
    rng = np.random.default_rng(0)
    b = small_L @ c + 1e-10 * rng.standard_normal(small_L.shape[0])
    c_hat = TikhonovNNLS(small_L, 1e-10, alpha=1e-6).solve(b)
    assert np.all(c_hat >= 0)


def test_effective_rank_monotone():
    sv = np.logspace(0, -6, 50)
    ranks = [effective_rank(sv, s, 1.0) for s in (1e-7, 1e-4, 1e-2, 10)]
    assert ranks == sorted(ranks, reverse=True) and ranks[0] == 50 and ranks[-1] == 0


def test_kronecker_singular_values(small_L):
    R = np.array([[2.0, 0.5], [0.0, 0.3]])
    J = env.joint_operator(small_L, R)
    s_direct = np.linalg.svd(J, compute_uv=False)
    s_kron = env.joint_singular_values(np.linalg.svd(small_L, compute_uv=False), np.linalg.svd(R, compute_uv=False))
    np.testing.assert_allclose(s_direct, s_kron[: len(s_direct)], rtol=1e-8)


def test_offset_projection_is_exact_profile():
    # least squares with explicit offset == least squares after centring
    rng = np.random.default_rng(3)
    t = np.linspace(0, 1, 200)
    Phi = np.column_stack([np.exp(-t / 0.1), np.exp(-t / 0.5)])
    y = Phi @ [1.0, 2.0] + 0.7 + 0.01 * rng.standard_normal(200)
    full = np.linalg.lstsq(np.column_stack([Phi, np.ones(200)]), y, rcond=None)[0][:2]
    Q, R, _, _ = env.reduce_time(Phi)
    red = np.linalg.solve(R, Q.T @ y)
    np.testing.assert_allclose(full, red, rtol=1e-10)


def test_crlb_matches_monte_carlo(small_L):
    t, Phi = class_curves(
        [Environment("imm", np.inf), Environment("v", 1e-2, 200e-9)], Environment("imm", np.inf)
    )
    _, R, _, _ = env.reduce_time(Phi)
    support, c, beta = np.array([5, 20]), np.array([6e-6, 4e-6]), np.array([0.3, 0.7])
    sigma_t = 2e-11
    sc, sb = env.crlb_known_support(small_L, R, sigma_t, support, c, beta)
    full_k = np.zeros(2 * SMALL.n_vox)
    for v, ci, bi in zip(support, c, beta):
        full_k[2 * v : 2 * v + 2] = [ci * bi, ci * (1 - bi)]
    rng = np.random.default_rng(11)
    est = np.array([env.estimate_known_support(small_L, R, env.simulate_reduced(small_L, R, full_k, sigma_t, rng), support, sigma_t)[1] for _ in range(300)])
    assert np.std(est, axis=0) == pytest.approx(sb, rel=0.2)


def test_relaxation_equations_w12():
    d, eta = 20e-9, 1e-3
    V = math.pi / 6 * d**3
    assert tau_neel(d) == pytest.approx(params.TAU0 * math.exp(params.K_ANIS * V / (params.KB * params.T_KELVIN)))
    assert tau_brown(d, eta) == pytest.approx(3 * eta * V / (params.KB * params.T_KELVIN))
    assert tau_eff(2.0, 3.0) == pytest.approx(1.2)
    assert tau_eff(2.0, np.inf) == 2.0


def test_class_curve_normalisation():
    ref = Environment("imm", np.inf)
    _, P = class_curves([ref], ref, t=np.array(params.T_AMP))
    assert P[0, 0] - P[1, 0] == pytest.approx(1.0)


def test_phantoms_deterministic_and_separated():
    a, sa = random_phantom(42)
    b, sb = random_phantom(42)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(sa, sb)
    cen = Grid().centers()[sa]
    if len(sa) > 1:
        d = np.linalg.norm(cen[:, None] - cen[None], axis=-1) + np.eye(len(sa))
        assert d.min() >= 2 * params.VOXEL_EDGE - 1e-12


def test_calibration_value():
    # chi_r derived from W12 detection-limit figures (docs/EVIDENCE.md)
    assert params.CHI_R == pytest.approx(2 * math.pi * 0.04**3 * 1e-12 / (params.MU0 * 200e-12 * 1.5e-3))
    assert 1e3 < params.CHI_R < 1.2e3
