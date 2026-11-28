"""Run every experiment, write results/*.json, results/*.npz and figures/*.png.

Usage:  uv run python scripts/run_all.py [--quick]
All randomness is seeded (see SEEDS). CPU only.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from mrxi_id import environment as envm
from mrxi_id import params as P
from mrxi_id.forward import system_matrix
from mrxi_id.geometry import Grid, coil_layout, homogeneous_layout, sensor_layout
from mrxi_id.identifiability import effective_rank, singular_values
from mrxi_id.phantoms import random_phantom
from mrxi_id.recon import TikhonovNNLS, metrics
from mrxi_id.relaxation import Environment, class_curves

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
SEEDS = dict(train=list(range(0, 16)), test=list(range(1000, 1050)), noise_base=20260000, beta_base=30260000)
DELTAS = {"6.37 mg": P.CUBE_FE_MASS, "1 mg": 1e-6, "0.1 mg": 1e-7}
ALPHAS = [10.0**e for e in range(-16, -2)]
DATA_Q = 4  # quadrature for synthetic data (finer than any reconstruction model)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 6, "font.size": 9})


BASELINE = {"homogeneous z": dict(color="#6e6e6e", marker="X", linestyle=(0, (1, 1))), "homogeneous x,y,z": dict(color="#a8a8a8", marker="*", linestyle=(0, (4, 2)))}


def style(i, label=None):
    """Categorical slots in fixed order (max 6); homogeneous-field baselines use neutral greys."""
    if label in BASELINE:
        return dict(BASELINE[label])
    if i >= 6:
        raise ValueError("more than 6 categorical series")
    return dict(color=COLORS[i], marker=MARKERS[i], linestyle=STYLES[i])


def dump(name, obj):
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))


_cache: dict = {}


def Lmat(n_coils, n_pos, mode="z", gap=P.SENSOR_GAP, quad=1, homog=None):
    key = (n_coils, n_pos, mode, gap, quad, homog)
    if key not in _cache:
        acts = homogeneous_layout(homog) if homog else coil_layout(n_coils)
        _cache[key] = system_matrix(acts, sensor_layout(n_pos, mode, gap=gap), Grid(), quad=quad)
    return _cache[key]


# ------------------------------------------------------------------ 0. setup facts
def setup_facts():
    g = Grid()
    coils = coil_layout(32)
    pts = g.centers()
    Bmax = np.max([np.linalg.norm(c.field(pts), axis=1) for c in coils], axis=0)
    m20 = 4.8e5 * np.pi / 6 * (20e-9) ** 3  # ASM bulk-magnetite Ms, only for the linearity check
    L1, L3, L4 = Lmat(32, 64), Lmat(32, 64, quad=3), Lmat(32, 64, quad=DATA_Q)
    out = dict(
        chi_r=P.CHI_R,
        turns_per_coil=coils[0].n_turns,
        coil_radius_m=coils[0].radius,
        max_coil_field_per_voxel_T=dict(min=Bmax.min(), median=float(np.median(Bmax)), max=Bmax.max()),
        langevin_xi_max=m20 * Bmax.max() / (P.KB * P.T_KELVIN),
        cube_peak_amplitude_T=float(np.abs(L1).max() * P.CUBE_FE_MASS),
        sensor_plane_z_m=float(sensor_layout(64).positions[0, 2]),
        rel_model_mismatch_point_vs_q4=float(np.linalg.norm(L1 - L4) / np.linalg.norm(L4)),
        rel_model_mismatch_q3_vs_q4=float(np.linalg.norm(L3 - L4) / np.linalg.norm(L4)),
    )
    # model error expressed as an equivalent per-channel rms on test phantoms
    rms1, rms3 = [], []
    for s in SEEDS["test"]:
        c, _ = random_phantom(s)
        rms1.append(np.sqrt(np.mean(((L4 - L1) @ c) ** 2)))
        rms3.append(np.sqrt(np.mean(((L4 - L3) @ c) ** 2)))
    out["model_error_rms_per_channel_T"] = dict(point=float(np.median(rms1)), q3=float(np.median(rms3)))
    dump("setup_facts", out)
    return out


# ------------------------------------------------------------------ 1. spectra
def spectra(quick=False):
    configs = []
    for nc in [4, 8, 16, 32, 64]:
        configs.append(dict(group="coils", label=f"{nc} coils", n_coils=nc, n_pos=64))
    configs.append(dict(group="coils", label="homogeneous z", n_coils=0, n_pos=64, homog="z"))
    configs.append(dict(group="coils", label="homogeneous x,y,z", n_coils=0, n_pos=64, homog="xyz"))
    for ns in [4, 9, 16, 36, 64, 128, 256]:
        configs.append(dict(group="sensors", label=f"{ns} sensors", n_coils=32, n_pos=ns))
    configs.append(dict(group="placement", label="64 z, 5 cm gap", n_coils=32, n_pos=64))
    configs.append(dict(group="placement", label="21 vector (63 ch)", n_coils=32, n_pos=21, mode="xyz"))
    configs.append(dict(group="placement", label="2 x 32 z layers", n_coils=32, n_pos=32, mode="two_layer"))
    configs.append(dict(group="placement", label="64 z, 2 cm gap", n_coils=32, n_pos=64, gap=0.02))
    configs.append(dict(group="placement", label="64 z, 10 cm gap", n_coils=32, n_pos=64, gap=0.10))
    rows, svs = [], {}
    for cfg in configs:
        L = Lmat(cfg["n_coils"], cfg["n_pos"], cfg.get("mode", "z"), cfg.get("gap", P.SENSOR_GAP), homog=cfg.get("homog"))
        sv = singular_values(L)
        svs[cfg["label"]] = sv
        r = dict(cfg, n_rows=L.shape[0], s_max=sv[0], s_min=sv[-1], cond=sv[0] / sv[-1])
        r["r_eff_sigma_ref"] = {k: effective_rank(sv, P.SIGMA_B_REF, d) for k, d in DELTAS.items()}
        r["r_eff_vs_sigma_6.37mg"] = {f"{s:.0e}": effective_rank(sv, s, P.CUBE_FE_MASS) for s in P.SIGMA_GRID}
        r["mass_resolution_mode1_mg_at_sigma_ref"] = P.SIGMA_B_REF / sv[0] * 1e6
        rows.append(r)
    dump("spectra", rows)
    np.savez(RES / "spectra_sv.npz", **{k.replace(" ", "_"): v for k, v in svs.items()})

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, grp, title in zip(axes, ["coils", "sensors", "placement"], ["Coil count (64 z sensors)", "Sensor count (32 coils)", "Placement (32 coils, ~64 channels)"]):
        sel = [r for r in rows if r["group"] == grp]
        if grp == "sensors":
            sel = [r for r in sel if r["n_pos"] in (4, 16, 64, 256)]
        for i, r in enumerate(sel):
            sv = svs[r["label"]]
            st = style(i, r["label"])
            ax.semilogy(np.arange(1, len(sv) + 1), sv * P.CUBE_FE_MASS, color=st["color"], linestyle=st["linestyle"], label=r["label"])
        ax.axhline(P.SIGMA_B_REF, color="#555555", lw=1)
        ax.text(500, P.SIGMA_B_REF * 1.6, "noise 1 pT", ha="right", fontsize=8, color="#555555")
        ax.set_title(title)
        ax.set_xlabel("singular value index i")
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("s_i x 6.37 mg  [T]")
    fig.suptitle("Singular-value spectra of L, scaled to one filled 1.2 cm cube", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_spectra.png")
    plt.close(fig)

    # effective rank vs noise for the coil-count group
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    sel = [r for r in rows if r["group"] == "coils"]
    sig = np.array(P.SIGMA_GRID)
    for i, r in enumerate(sel):
        ax.semilogx(sig * 1e12, [r["r_eff_vs_sigma_6.37mg"][f"{s:.0e}"] for s in sig], **style(i, r["label"]), label=r["label"])
    ax.set_xlabel("noise std per relaxation amplitude [pT]")
    ax.set_ylabel("effective rank (delta = 6.37 mg)")
    ax.set_title("Effective rank of L, 500 voxels, 64 z sensors")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_effective_rank.png")
    plt.close(fig)
    return rows


# ------------------------------------------------------------------ 2. reconstruction
def evaluate(L_rec, L_data, sigma, train, test, noise_tag):
    centers = Grid().centers()

    def run(solver, seeds, salt):
        out = []
        for s in seeds:
            c, src = random_phantom(s)
            rng = np.random.default_rng([SEEDS["noise_base"], s, salt])
            b = L_data @ c + sigma * rng.standard_normal(L_data.shape[0])
            out.append(metrics(c, solver.solve(b), centers, src))
        return out

    best = None
    for a in ALPHAS:
        sol = TikhonovNNLS(L_rec, sigma, a)
        err = np.mean([m["rel_l2"] for m in run(sol, train, 1)])
        if best is None or err < best[0]:
            best = (err, a, sol)
    _, a, sol = best
    res = run(sol, test, 2)
    summ = {k: dict(median=float(np.nanmedian([m[k] for m in res])), p90=float(np.nanpercentile([m[k] for m in res], 90))) for k in res[0]}
    return dict(alpha=a, noise=noise_tag, **summ)


def recon_budget(quick=False):
    train, test = SEEDS["train"], SEEDS["test"]
    ncs, nss = ([8, 32], [16, 64]) if quick else ([4, 8, 16, 32, 64], [9, 16, 36, 64, 128])
    rows = []
    for nc in ncs:
        for ns in nss:
            Ld = Lmat(nc, ns, quad=DATA_Q)
            for q in (1, 3):
                t0 = time.time()
                r = evaluate(Lmat(nc, ns, quad=q), Ld, P.SIGMA_B_REF, train, test, "1 pT")
                r.update(n_coils=nc, n_pos=ns, budget=nc * ns, recon_quad=q, seconds=time.time() - t0)
                rows.append(r)
                print(f"  budget nc={nc} ns={ns} q={q}: mass {r['total_mass_rel']['median']:.3f} loc {r['loc_err_mm']['median']:.2f} mm ({r['seconds']:.0f}s)", flush=True)
    dump("recon_budget", rows)

    rows_noise = []
    Ld = Lmat(32, 64, quad=DATA_Q)
    for s in P.SIGMA_GRID:
        for q in (1, 3):
            r = evaluate(Lmat(32, 64, quad=q), Ld, s, train, test, f"{s:.0e}")
            r.update(sigma=s, recon_quad=q)
            rows_noise.append(r)
    # matched-model reference (inverse crime, noise only), clearly labelled
    for s in P.SIGMA_GRID:
        r = evaluate(Ld, Ld, s, train, test, f"{s:.0e}")
        r.update(sigma=s, recon_quad="matched_q4")
        rows_noise.append(r)
    dump("recon_noise", rows_noise)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for qi, q in enumerate((1, 3)):
        for i, nc in enumerate(ncs):
            sel = sorted([r for r in rows if r["n_coils"] == nc and r["recon_quad"] == q], key=lambda r: r["budget"])
            st = style(i)
            kw = dict(color=st["color"], marker=st["marker"], linestyle="-" if q == 3 else "--", label=f"{nc} coils, q={q}")
            axes[0].loglog([r["budget"] for r in sel], [r["total_mass_rel"]["median"] * 100 for r in sel], **kw)
            axes[1].semilogx([r["budget"] for r in sel], [r["loc_err_mm"]["median"] for r in sel], **kw)
    axes[0].set_ylabel("median total-mass error [%]")
    axes[1].set_ylabel("median localisation error [mm]")
    for ax in axes:
        ax.set_xlabel("measurement budget N_coils x N_sensors")
    axes[1].legend(fontsize=6.5, frameon=False, ncol=2)
    fig.suptitle("Held-out phantoms (50), sigma = 1 pT, data from q=4 quadrature; dashed: point-voxel model, solid: q=3 model", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_recon_budget.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, q in enumerate([1, 3, "matched_q4"]):
        sel = [r for r in rows_noise if r["recon_quad"] == q]
        lab = {1: "point-voxel model", 3: "q=3 model", "matched_q4": "matched model (inverse crime)"}[q]
        axes[0].loglog([r["sigma"] * 1e12 for r in sel], [r["total_mass_rel"]["median"] * 100 for r in sel], **style(i), label=lab)
        axes[1].semilogx([r["sigma"] * 1e12 for r in sel], [r["loc_err_mm"]["median"] for r in sel], **style(i), label=lab)
    axes[0].set_ylabel("median total-mass error [%]")
    axes[1].set_ylabel("median localisation error [mm]")
    for ax in axes:
        ax.set_xlabel("noise std per amplitude [pT]")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Noise sweep at 32 coils x 64 sensors (50 held-out phantoms)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_recon_noise.png")
    plt.close(fig)
    return rows, rows_noise


# ------------------------------------------------------------------ 3. environment
IMM = Environment("immobilised", np.inf)
DH = 200e-9  # ASM: hydrodynamic diameter for the two-viscosity scenarios (inside W12's 50 nm-5 um window)
SCENARIOS = {
    "immobilised vs free single particles (water)": (IMM, Environment("water, d_h=d_c+20nm", P.ETA_WATER)),
    "immobilised vs 10 mPa s (d_h 200 nm)": (IMM, Environment("10 mPa s", 1e-2, DH)),
    "1 vs 10 mPa s (d_h 200 nm)": (Environment("1 mPa s", 1e-3, DH), Environment("10 mPa s", 1e-2, DH)),
    "1 vs 5 mPa s (d_h 200 nm)": (Environment("1 mPa s", 1e-3, DH), Environment("5 mPa s", 5e-3, DH)),
    "1 vs 2 mPa s (d_h 200 nm)": (Environment("1 mPa s", 1e-3, DH), Environment("2 mPa s", 2e-3, DH)),
    "1 vs 1.5 mPa s (d_h 200 nm)": (Environment("1 mPa s", 1e-3, DH), Environment("1.5 mPa s", 1.5e-3, DH)),
}
SIGMA_T = [1e-13, 1e-12, 1e-11, 1e-10, 1e-9]


def environment_study(quick=False):
    L = Lmat(32, 64)
    svL = singular_values(L)
    peak = np.abs(L).max() * P.CUBE_FE_MASS
    test = SEEDS["test"][: (10 if quick else 50)]
    out, curves = {}, {}
    for name, (e1, e2) in SCENARIOS.items():
        t, Phi = class_curves([e1, e2], IMM)
        curves[name] = (t, Phi)
        _, R, svR, cos = envm.reduce_time(Phi)
        amp = Phi[np.searchsorted(t, P.T_AMP[0])] - Phi[np.searchsorted(t, P.T_AMP[1])]
        ref_norm = float(np.linalg.norm(class_curves([IMM], IMM)[1][:, 0] - class_curves([IMM], IMM)[1][:, 0].mean()))
        rec = dict(env1=e1.name, env2=e2.name, svR=svR.tolist(), env_penalty=float(svR[1] / svR[0]), ref_curve_norm=ref_norm, sigma_b_equiv_per_sigma_t=1.0 / ref_norm, cos_after_offset=cos, amplitude_window=amp.tolist(), sigma_t={})
        for st in SIGMA_T:
            n_mass = int(np.sum(svL * svR[0] * P.CUBE_FE_MASS / st >= 1))
            n_env = int(np.sum(svL * svR[1] * P.CUBE_FE_MASS / st >= 1))
            sb_all, sc_all = [], []
            for s in test:
                c, src = random_phantom(s)
                beta = np.random.default_rng([SEEDS["beta_base"], s]).uniform(0.2, 0.8, len(src))
                sc, sb = envm.crlb_known_support(L, R, st, src, c[src], beta)
                sb_all += list(sb)
                sc_all += list(sc / c[src])
            sb_all, sc_all = np.array(sb_all), np.array(sc_all)
            rec["sigma_t"][f"{st:.0e}"] = dict(
                snr_peak=peak / st,
                n_mass_modes=n_mass,
                n_env_modes=n_env,
                crlb_beta_median=float(np.median(sb_all)),
                crlb_mass_rel_median=float(np.median(sc_all)),
                frac_beta_std_lt_0p1=float(np.mean(sb_all < 0.1)),
                frac_mass_rel_lt_0p1=float(np.mean(sc_all < 0.1)),
            )
        out[name] = rec
        print(f"  env {name}: svR={svR}, cos={cos:.4f}", flush=True)

    # Monte Carlo with geometric model mismatch, known support, sigma_t = 1 pT
    mc = {}
    L4, L3 = Lmat(32, 64, quad=DATA_Q), Lmat(32, 64, quad=3)
    n_ph, n_rep = (5, 5) if quick else (20, 20)

    def phantom_k(s):
        c, src = random_phantom(s)
        beta = np.random.default_rng([SEEDS["beta_base"], s]).uniform(0.2, 0.8, len(src))
        k = np.zeros(2 * Grid().n_vox)
        k[2 * src], k[2 * src + 1] = c[src] * beta, c[src] * (1 - beta)
        return c, src, beta, k

    def summarise(v):
        return dict(beta_bias=float(np.mean([a for a, _ in v])), beta_rmse=float(np.sqrt(np.mean([a * a for a, _ in v]))), mass_rel_bias=float(np.mean([b for _, b in v])), mass_rel_rmse=float(np.sqrt(np.mean([b * b for _, b in v]))))

    for name in ["immobilised vs 10 mPa s (d_h 200 nm)", "1 vs 10 mPa s (d_h 200 nm)", "1 vs 2 mPa s (d_h 200 nm)"]:
        _, R, _, _ = envm.reduce_time(curves[name][1])
        recs = {1: [], 3: [], "matched": []}
        for s in SEEDS["test"][:n_ph]:
            c, src, beta, k = phantom_k(s)
            for rep in range(n_rep):
                y = envm.simulate_reduced(L4, R, k, 1e-12, np.random.default_rng([SEEDS["noise_base"], s, 77, rep]))
                for key, Lr in ((1, L), (3, L3), ("matched", L4)):
                    ch, bh = envm.estimate_known_support(Lr, R, y, src, 1e-12)
                    recs[key] += list(zip(bh - beta, (ch - c[src]) / c[src]))
        mc[name] = {str(kk): summarise(v) for kk, v in recs.items()}
    out["_monte_carlo_known_support_sigma_1pT"] = mc

    # class-curve mismatch: data generated with perturbed particle/environment parameters,
    # reconstructed with nominal curves; geometry matched (L4) so only the curve error acts
    cm = {}
    perturb = {
        "d_h +5%": dict(dh_scale=1.05, kw={}),
        "core sigma_ln +10%": dict(dh_scale=1.0, kw=dict(sigma_ln=P.CORE_SIGMA_LN * 1.1)),
        "tau0 x2": dict(dh_scale=1.0, kw=dict(tau0=2 * P.TAU0)),
    }
    for name in ["immobilised vs 10 mPa s (d_h 200 nm)", "1 vs 10 mPa s (d_h 200 nm)", "1 vs 2 mPa s (d_h 200 nm)"]:
        e1, e2 = SCENARIOS[name]
        t, Phi = curves[name]
        Q, R, _, _ = envm.reduce_time(Phi)
        cm[name] = {}
        for pname, pp in perturb.items():
            def scaled(e):
                return e if e.d_h_fixed is None else Environment(e.name, e.eta, e.d_h_fixed * pp["dh_scale"])
            _, Phi_true = class_curves([scaled(e1), scaled(e2)], IMM, t=t, **pp["kw"])
            R_true = Q.T @ (Phi_true - Phi_true.mean(0, keepdims=True))
            recs = []
            for s in SEEDS["test"][:n_ph]:
                c, src, beta, k = phantom_k(s)
                for rep in range(max(1, n_rep // 4)):
                    y = envm.simulate_reduced(L4, R_true, k, 1e-12, np.random.default_rng([SEEDS["noise_base"], s, 88, rep]))
                    ch, bh = envm.estimate_known_support(L4, R, y, src, 1e-12)
                    recs += list(zip(bh - beta, (ch - c[src]) / c[src]))
            cm[name][pname] = summarise(recs)
    out["_class_curve_mismatch_sigma_1pT"] = cm

    # profile likelihood over an unknown second viscosity (eta_1 = 1 mPa s known)
    prof = {}
    eta_grid = np.exp(np.linspace(np.log(1.1e-3), np.log(30e-3), 15 if quick else 121))
    t = curves["1 vs 2 mPa s (d_h 200 nm)"][0]
    e1 = Environment("1 mPa s", 1e-3, DH)
    c, src, beta, k = phantom_k(SEEDS["test"][0])
    A_true = L4[:, src] * 1.0
    for eta_true in (2e-3, 10e-3):
        _, Phi_true = class_curves([e1, Environment("true", eta_true, DH)], IMM, t=t)
        clean = (A_true * (c[src] * beta)) .sum(1)[:, None] * Phi_true[:, 0][None] + (A_true * (c[src] * (1 - beta))).sum(1)[:, None] * Phi_true[:, 1][None]
        for st in (1e-12, 1e-10):
            D = clean + st * np.random.default_rng([SEEDS["noise_base"], 99, int(eta_true * 1e4), int(-np.log10(st))]).standard_normal(clean.shape)
            Dc = D - D.mean(1, keepdims=True)
            tot = float(np.sum(Dc**2))
            chi2 = []
            for eta2 in eta_grid:
                _, Phi_m = class_curves([e1, Environment("m", eta2, DH)], IMM, t=t)
                Qm, Rm, _, _ = envm.reduce_time(Phi_m)
                Y = Dc @ Qm
                yv = Y.ravel()
                J = envm.joint_operator(L4[:, src], Rm)
                kk = envm.estimate_known_support(L4, Rm, yv, src, st)
                kfit = envm.to_k(kk[0], np.nan_to_num(kk[1]))
                chi2.append((tot - float(np.sum(Y**2)) + float(np.sum((yv - J @ kfit) ** 2))) / st**2)
            chi2 = np.array(chi2)
            d = chi2 - chi2.min()
            inside = eta_grid[d < 3.84]
            prof[f"eta2_true={eta_true*1e3:g} mPa s, sigma_t={st:.0e}"] = dict(eta_hat_mPa_s=float(eta_grid[np.argmin(chi2)] * 1e3), ci95_mPa_s=[float(inside.min() * 1e3), float(inside.max() * 1e3)], delta_chi2=d.tolist())
    out["_profile_eta2"] = dict(eta_grid_mPa_s=(eta_grid * 1e3).tolist(), phantom_seed=SEEDS["test"][0], recon_quad="matched_q4", data_quad=DATA_Q, runs=prof)

    # dead-time sensitivity of the free-particle scenario
    dt = {}
    e1, e2 = SCENARIOS["immobilised vs free single particles (water)"]
    for tdead in (150e-6, 200e-6, 400e-6, 1e-3):
        from mrxi_id.relaxation import sample_times as st_fn
        tt = st_fn(t_dead=tdead)
        _, Phi_d = class_curves([e1, e2], IMM, t=tt)
        _, Rd, svd_, _ = envm.reduce_time(Phi_d)
        sb_all = []
        for s in test:
            cc_, src_ = random_phantom(s)
            bb = np.random.default_rng([SEEDS["beta_base"], s]).uniform(0.2, 0.8, len(src_))
            sb_all += list(envm.crlb_known_support(L, Rd, 1e-12, src_, cc_[src_], bb)[1])
        dt[f"{tdead*1e6:.0f} us"] = dict(svR=svd_.tolist(), env_penalty=float(svd_[1] / svd_[0]), crlb_beta_median_sigma_1pT=float(np.median(sb_all)))
    out["_dead_time_free_particles"] = dt

    # full-grid joint reconstruction (unknown support)
    centers = Grid().centers()
    fg = []
    for name in ["immobilised vs 10 mPa s (d_h 200 nm)", "1 vs 2 mPa s (d_h 200 nm)"]:
        _, R, _, _ = envm.reduce_time(curves[name][1])
        Jd, Jr = envm.joint_operator(L4, R), envm.joint_operator(L3, R)
        for st in (1e-12, 1e-11):
            def score(sol, seeds, salt):
                res = []
                for s in seeds:
                    c, src, beta, k = phantom_k(s)
                    y = Jd @ k + st * np.random.default_rng([SEEDS["noise_base"], s, salt]).standard_normal(Jd.shape[0])
                    kh = sol.solve(y).reshape(-1, 2)
                    chat = kh.sum(1)
                    m = metrics(c, chat, centers, src)
                    cell = np.argmin(np.linalg.norm(centers[:, None] - centers[src][None], axis=-1), axis=1)
                    berr = []
                    for j in range(len(src)):
                        tot = chat[cell == j].sum()
                        berr.append(abs(kh[cell == j, 0].sum() / tot - beta[j]) if tot > 0 else np.nan)
                    m["beta_abs_err"] = float(np.nanmean(berr))
                    res.append(m)
                return res

            best = None
            for a in [1e-14, 1e-12, 1e-10, 1e-8, 1e-6]:
                sol = TikhonovNNLS(Jr, st, a)
                e = np.mean([m["rel_l2"] for m in score(sol, SEEDS["train"][:8], 5)])
                if best is None or e < best[0]:
                    best = (e, a, sol)
            res = score(best[2], SEEDS["test"][: (5 if quick else 20)], 6)
            fg.append(dict(scenario=name, sigma_t=st, alpha=best[1], recon_quad=3, data_quad=DATA_Q, **{k: dict(median=float(np.nanmedian([m[k] for m in res])), p90=float(np.nanpercentile([m[k] for m in res], 90))) for k in res[0]}))
            print(f"  joint {name} sigma_t={st:.0e}: mass {fg[-1]['total_mass_rel']['median']:.3f} beta {fg[-1]['beta_abs_err']['median']:.4f}", flush=True)
    out["_full_grid_joint_recon"] = fg
    dump("environment", out)

    # figures
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
    t = curves["1 vs 2 mPa s (d_h 200 nm)"][0]
    show = ["immobilised vs free single particles (water)", "immobilised vs 10 mPa s (d_h 200 nm)", "1 vs 10 mPa s (d_h 200 nm)", "1 vs 2 mPa s (d_h 200 nm)"]
    envs_seen = {}
    for nm in show:
        for j, e in enumerate(SCENARIOS[nm]):
            envs_seen.setdefault(e.name, curves[nm][1][:, j])
    for i, (en, ph) in enumerate(envs_seen.items()):
        st = style(i)
        axes[0].loglog(t, np.maximum(ph, 1e-6), color=st["color"], linestyle=st["linestyle"], label=en)
    axes[0].axvspan(*P.T_AMP, color="#eeeeee", zorder=0)
    axes[0].set_ylim(1e-4, 50)
    axes[0].set_xlabel("time after switch-off [s]")
    axes[0].set_ylabel("phi(t), units of reference amplitude")
    axes[0].set_title("Class relaxation curves (grey: S22 amplitude window)")
    axes[0].legend(fontsize=7, frameon=False)
    names = [n for n in SCENARIOS]
    for i, nm in enumerate(names):
        sel = out[nm]["sigma_t"]
        snr = [sel[f"{s:.0e}"]["snr_peak"] for s in SIGMA_T]
        axes[1].loglog(snr, [max(sel[f"{s:.0e}"]["crlb_beta_median"], 1e-6) for s in SIGMA_T], **style(i), label=nm)
    axes[1].axhline(0.1, color="#555555", lw=1)
    axes[1].set_xlabel("peak SNR of one 6.37 mg cube per sample")
    axes[1].set_ylabel("median CRLB std of beta")
    axes[1].set_title("Known-support CRLB, 32 coils x 64 sensors")
    axes[1].legend(fontsize=6, frameon=False)
    pr = out["_profile_eta2"]
    for i, (lab, r) in enumerate(pr["runs"].items()):
        axes[2].semilogx(pr["eta_grid_mPa_s"], np.minimum(r["delta_chi2"], 60), color=COLORS[i], linestyle=STYLES[i], label=lab)
    axes[2].axhline(3.84, color="#555555", lw=1)
    axes[2].set_ylim(0, 60)
    axes[2].set_xlabel("assumed second viscosity eta_2 [mPa s]")
    axes[2].set_ylabel("profile delta chi^2 (clipped at 60)")
    axes[2].set_title("Profile over eta_2 (eta_1 = 1 mPa s known)")
    axes[2].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_environment.png")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    t0 = time.time()
    meta = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, machine=platform.machine(), quick=args.quick, seeds=SEEDS, alphas=ALPHAS, data_quad=DATA_Q, sigma_ref=P.SIGMA_B_REF)
    print("setup facts", flush=True)
    meta["setup"] = setup_facts()
    print("spectra", flush=True)
    spectra(args.quick)
    print("reconstruction", flush=True)
    recon_budget(args.quick)
    print("environment", flush=True)
    environment_study(args.quick)
    meta["runtime_s"] = time.time() - t0
    dump("run_meta", meta)
    print(f"done in {meta['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
