# Evidence record

Audit trail for every number reported in the README. Simulation only; no hardware data
were used, and nothing here is a claim about a real MRXI system.

## 1. What was run

| Item | Value |
|---|---|
| Entry point | `uv run python scripts/run_all.py` (full) |
| Tests | `uv run pytest -q` |
| Environment | project uv venv, `uv.lock`; Python, NumPy and SciPy versions recorded in `results/run_meta.json` |
| Hardware | CPU only (Apple arm64); no GPU or MPS code paths exist |
| Wall time | recorded in `results/run_meta.json` (`runtime_s`) |
| Outputs | `results/*.json`, `results/spectra_sv.npz`, `results/run_log.txt`, `figures/fig1..fig5.png` |

Reproducibility checks performed (same machine and library versions): the
`setup_facts`, `spectra` and `environment` stages were re-run after the full run and
their JSON files were byte-identical; one reconstruction configuration
(32 coils x 64 sensors, q = 3) was re-evaluated and every metric matched exactly.
The remaining reconstruction configurations were not re-run. All randomness is
seeded (section 4). Bit-identity across other BLAS builds or CPUs is not claimed.

Run record: full run 1270 s (`results/run_meta.json`), Python 3.12.2, NumPy 2.5.5,
SciPy 1.18.1, exit code 0 (`results/run_log.txt`). After the full run, the figure
code was changed in two places: grey baselines instead of a reused colour (fig1,
fig2), and a lower clipping floor in fig5. Only those stages were regenerated, and
their JSON outputs were byte-identical to the full run.

Tests: `uv run pytest -q`, 19 passed.

## 2. Sources and how they were accessed

| Key | Reference | Access |
|---|---|---|
| W12 | Wiekhorst F, Steinhoff U, Eberbeck D, Trahms L. *Magnetorelaxometry assisting biomedical applications of magnetic nanoparticles.* Pharm Res 29(5):1189-1202, 2012. doi:10.1007/s11095-011-0630-3 | Full text, open access (PMC3332344), retrieved through the Europe PMC REST API |
| L14 | Liebl M, Steinhoff U, Wiekhorst F, Haueisen J, Trahms L. *Quantitative imaging of magnetic nanoparticles by magnetorelaxometry with multiple excitation coils.* Phys Med Biol 59(21):6607-6620, 2014. doi:10.1088/0031-9155/59/21/6607 | Abstract only (PMID 25321617); full text not openly available |
| S22 | Schier P, Liebl M, Steinhoff U, Wiekhorst F, Baumgarten D, et al. *Experimental demonstration of improved magnetorelaxometry imaging performance using optimized coil configurations.* Med Phys 49:3361-3374, 2022. doi:10.1002/mp.15594 | Full text, open access (PMC9311073), via Europe PMC |

S22 was added because the L14 abstract does not give coil, sensor or protocol
geometry. S22 is from the same group and uses the same linear model `L x = b` with x
the voxel MNP masses (S22 Eq. 1-2).

What L14's abstract supports and is used here: the multi-coil principle (sequential
inhomogeneous magnetisation, one coil at a time), the phantom scale (54 gypsum cubes
of 1 cm^3, 12 filled), 48 excitation coils, and the reported quantification deviation
below 4% with multiple coils versus about 9% with homogeneous MRX. None of L14's
internal parameters were available, and none are used.

## 3. Parameters and provenance

Tags: [W12], [S22], [L14] = value taken from that source; [DER] = derived here from
cited values; [ASM] = assumption made for this simulation.

### Physics

| Symbol | Value | Tag | Note |
|---|---|---|---|
| mu0 | 4 pi x 1e-7 V s/(A m) | [W12] | below Eq. 12 |
| T | 290 K | [W12] | Fig. 2 caption |
| K | 1e4 J/m^3 | [W12] | effective anisotropy, Fig. 1-2 |
| eta (water) | 1e-3 Pa s | [W12] | Fig. 2 caption |
| tau0 | 1e-9 s | [ASM] | inside the 1e-12 to 1e-8 s range stated with W12 Eq. 4 |
| core diameter | log-normal, median 20 nm | [S22]/[ASM] | S22 reports a mean core diameter of 20 nm; using it as the median is an assumption |
| core spread sigma_ln | 0.2 | [ASM] | |
| shell thickness | 10 nm | [ASM] | W12 Fig. 1 illustrates 5 and 10 nm shells |
| d_h (two-viscosity scenarios) | 200 nm | [ASM] | within W12's detectable 50 nm to 5 um Brownian window |
| eta_2 | 1.5, 2, 5, 10 mPa s | [ASM] | illustrative contrasts |
| Neel, Brown, effective tau | W12 Eq. 4, 5, 6 | [W12] | |
| ensemble curve | W12 Eq. 7, 10, 11, low-field Langevin weight V^2 | [W12]/[ASM] | field dependence of tau during magnetisation neglected |

### Protocol and geometry

| Quantity | Value | Tag |
|---|---|---|
| magnetising time | 1 s | [W12], [S22] |
| dead time | 150 us | [S22] |
| recording | 2 s at 1 kHz | [S22] |
| amplitude definition | b = B(0.1 s) - B(1.1 s) | [S22] |
| ROI | 10 x 10 x 5 voxels of 1.2 cm (12 x 12 x 6 cm) | [S22] |
| mass per filled cube | 6.37 mg Fe | [S22] |
| coil faces | -y, +y, -z, +z (cuboidal) | [S22] |
| coil standoff from ROI | 3 mm | [S22] |
| coil diameter | 2 cm (regular cuboidal grid) | [S22] |
| PCB thickness, spirals on both faces | 1.6 mm | [S22] |
| wire width + gap | 0.25 + 0.4 mm | [S22] |
| spiral inner radius | 0.1 x outer radius | [ASM]; gives 14 turns per face, 28 in total |
| coil current | 1 A | [S22] |
| reference coil count | 32 | [S22] |
| sensor plane | 5 cm above the top PCB | [S22] |
| sensor disc diameter | 20 cm | [S22] |
| in-plane sensor pattern | Vogel spiral | [ASM]; the PTB 304-channel layout is not reproduced |
| two-layer spacing | 4 cm | [ASM] |
| homogeneous field | 1 mT | [W12] (PTB Helmholtz setup) |

### Calibration of the relaxation moment per mass (DER)

W12 reports that, with the single-channel device, about 200 ng Fe could be "safely
detected" at a sample-sensor distance of about 40 mm, where relaxation amplitudes
down to about 1 pT are identified, with a typical magnetising field of about 1.5 mT.
Using the on-axis dipole relation (W12 Eq. 14):

    m   = 2 pi z^3 dB / mu0 = 3.2e-10 A m^2
    chi_r = m / (mass * B_mag) = 3.2e-10 / (2e-10 kg * 1.5e-3 T) = 1.07e3 A m^2 / (kg T)

Cross-check (order of magnitude only, uses an [ASM] bulk magnetite saturation
magnetisation of 4.8e5 A/m): the low-field Langevin equilibrium moment for 20 nm
cores is about 2e4 A m^2/(kg Fe T). The derived chi_r is therefore about 5% of
the equilibrium value, which is consistent with only part of the size distribution
relaxing inside the measurement window. chi_r sets the absolute signal scale: all
"mass resolvable" statements scale as sigma / chi_r.

### Noise

| Quantity | Value | Tag |
|---|---|---|
| reference amplitude noise sigma_b | 1 pT | [ASM], anchored to W12 ("down to 1 pT" amplitudes identified) |
| sweep | 0.1 to 100 pT | [ASM] |
| per-sample noise sigma_t (environment study) | 0.1 pT to 1 nT | [ASM] |
| W12 context | SQUID floor 1.5 fT/sqrt(Hz); about 10 pT detectable in the 304-channel open-door protocol | [W12] |

Noise is white, Gaussian and independent across channels. Environmental noise,
coil-induced artefacts and SQUID transients are not modelled.

## 4. Seeds

| Purpose | Seed(s) |
|---|---|
| training phantoms (regularisation choice) | 0..15 |
| held-out test phantoms | 1000..1049 |
| measurement noise | `np.random.default_rng([20260000, phantom_seed, salt])` |
| environment fractions beta | `np.random.default_rng([30260000, phantom_seed])`, beta ~ U(0.2, 0.8) |
| phantom layout | `np.random.default_rng(phantom_seed)`: 1-4 single-voxel sources, at least 2 voxel edges apart, mass U(0.5, 1.5) x 6.37 mg |

Training and test phantoms never overlap. The regularisation weight is chosen on the
training phantoms only (minimum mean relative L2 error) and then frozen for the test set.

## 5. Avoiding the inverse crime

Synthetic data are always generated with a 4 x 4 x 4 midpoint-rule integration over
each voxel (q = 4). Reconstructions use either the point-voxel model (q = 1, the
standard choice) or a 3 x 3 x 3 model (q = 3). A "matched" q = 4 reconstruction is
reported only as a labelled reference for the noise-only limit.

## 6. Results (values copied from `results/*.json`)

### 6.1 Setup facts (`setup_facts.json`)

| Quantity | Value |
|---|---|
| chi_r | 1066.7 A m^2/(kg T) |
| turns per coil (2 x 14) | 28 |
| largest coil field at a voxel centre: min / median / max over voxels | 6.4 uT / 42.9 uT / 0.335 mT |
| Langevin xi at the largest field (20 nm core, ASM Ms) | 0.168 |
| peak amplitude of one 6.37 mg cube (32 x 64) | 1.96 nT |
| sensor plane height (ROI centre at z = 0) | 8.46 cm |
| ||L_q1 - L_q4|| / ||L_q4|| | 9.49% |
| ||L_q3 - L_q4|| / ||L_q4|| | 0.59% |
| model-error rms per channel on test phantoms: q1 / q3 | 2.02 pT / 0.086 pT |

### 6.2 Identifiability (`spectra.json`, `spectra_sv.npz`)

r_eff(sigma = 1 pT, delta) out of 500 voxels:

| Setup | 6.37 mg | 1 mg | 0.1 mg | cond |
|---|---:|---:|---:|---:|
| 4 / 8 / 16 / 32 / 64 coils, 64 z sensors | 116 / 193 / 289 / 388 / 445 | 72 / 124 / 199 / 298 / 363 | 32 / 62 / 106 / 172 / 233 | 4.3e6 / 6.9e9 / 2.6e7 / 1.7e6 / 2.9e5 |
| homogeneous z / x,y,z, 64 sensors | 64 / 135 | 64 / 106 | 60 / 71 | 2.8e3 / 6.9e7 |
| 32 coils, 4 / 9 / 16 / 36 / 64 / 128 / 256 sensors | 128 / 263 / 332 / 375 / 388 / 408 / 419 | 126 / 206 / 251 / 282 / 298 / 317 / 333 | 88 / 118 / 136 / 152 / 172 / 199 / 217 | |
| 32 coils, 21 vector (63 ch) / 2 x 32 layers / 2 cm gap / 10 cm gap | 388 / 375 / 471 / 270 | 294 / 282 / 408 / 191 | 158 / 150 / 281 / 96 | |

r_eff(delta = 6.37 mg) vs sigma (0.1, 0.3, 1, 3, 10, 30, 100 pT), 32 coils x 64 sensors:
467, 437, 388, 335, 275, 219, 146.

### 6.3 Reconstruction (`recon_budget.json`, `recon_noise.json`)

50 held-out phantoms (seeds 1000-1049), alpha chosen on seeds 0-15 by mean relative
L2 error. Selected rows are in the README. The full grid (5 coil counts x 5 sensor
counts x 2 models) is in `recon_budget.json` with median and 90th percentile of
total-mass error (absolute and signed), relative L2, centroid and peak localisation
error, per-source mass error and Pearson CC.

Observed in every configuration: median signed total-mass error = median absolute
total-mass error (systematic over-estimation by NNLS).

### 6.4 Environment (`environment.json`)

* Class-curve singular values, penalty and CRLB summaries for 6 pairs and 5 noise
  levels (sigma_t = 0.1 pT to 1 nT): key `<pair>.sigma_t`.
* Monte Carlo, known support, 20 phantoms x 20 noise draws, sigma_t = 1 pT, data q4,
  estimates with q1 / q3 / matched: `_monte_carlo_known_support_sigma_1pT`. For
  1 vs 10 mPa s, beta rmse 0.0050 / 0.00036 / 0.00025, mass rmse 5.3% / 0.28% / 0.031%.
  The matched-model beta rmse (0.00025) is of the same order as the CRLB median
  (0.00014). The two statistics differ (rms over all sources vs median), so this is
  not a calibration test; the direct CRLB check is the unit test below.
* Class-curve mismatch, 20 phantoms x 5 draws: `_class_curve_mismatch_sigma_1pT`
  (table in README).
* Profile likelihood over eta_2, phantom seed 1000, 121-point log grid
  1.1 to 30 mPa s (step 2.8%), matched geometry: `_profile_eta2`.
* Dead-time sensitivity, free single particles: `_dead_time_free_particles`.
* Full-grid joint reconstruction, 20 test phantoms, alpha from {1e-14 ... 1e-6} on
  8 training phantoms (selected 1e-14 in all four runs): `_full_grid_joint_recon`.

The CRLB code was checked against Monte Carlo in `tests/test_recon_env.py`
(empirical std of beta within 20% of the CRLB over 300 draws).

## 7. Claims the evidence supports

1. In the simulated S22-like cuboidal setup (32 coils, 64 z sensors, chi_r as derived,
   1 pT white amplitude noise), 388 of 500 singular modes of L carry a 6.37 mg pattern
   above noise, 298 a 1 mg pattern and 172 a 0.1 mg pattern.
2. Across the layouts tested, increasing coil count raises the effective rank more
   than increasing sensor count at equal measurement budget, and reconstructions
   follow the same ordering (1024 amplitudes: 14% vs 33% total-mass error for
   64 x 16 vs 8 x 128).
3. Point-voxel discretisation error (about 2 pT rms per channel) exceeds the 1 pT
   noise and caps total-mass accuracy at about 12% or worse for 32 x 64; a 3 x 3 x 3
   voxel model removes most of it.
4. NNLS with or without Tikhonov over-estimates total mass systematically under
   noise (+9.6% at 1 pT even with the matched model, 32 x 64).
5. With amplitude-only data, mass and environment fraction are not identifiable (one
   number per channel). With time-resolved data and exactly known class curves they
   are separable; the known-support CRLB std of beta is below 0.1 for at least 83% of
   sources at per-sample peak SNR 20 for viscosity ratios of 2 or more, and for 63%
   at ratio 1.5.
6. Separation is limited in practice by class-curve knowledge: a 5% hydrodynamic-size
   error biases beta by up to 0.22, and a 10% size-spread error biases mass by up to
   22%. For free single particles, identifiability is lost between 400 us and 1 ms
   dead time.

## 8. Claims the evidence does NOT support

* Anything about a real MRXI device, real noise, or real particle systems.
* The absolute mass scale: it rests on the chi_r calibration (section 3).
* Performance for extended or smooth MNP distributions, other ROI sizes, or
  optimised (non-regular) coil layouts.
* That the environment separation would survive unknown or mis-specified relaxation
  curves; the mismatch test shows it does not, beyond small errors.
* Comparisons with L14's reported 4% and 9% deviations: the L14 setup and protocol
  were not available and were not reproduced.

## 9. Limitations

See the README "Limitations" section; all apply to this record.
