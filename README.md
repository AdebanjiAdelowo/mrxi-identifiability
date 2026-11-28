# mrxi-identifiability

[![Scientific CI](https://github.com/AdebanjiAdelowo/mrxi-identifiability/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AdebanjiAdelowo/mrxi-identifiability/actions/workflows/ci.yml)

A simulation study of what a multi-coil magnetorelaxometry imaging (MRXI) setup can
and cannot resolve. It covers:

1. A 3D linear forward model `b = L c` that maps voxel iron masses to relaxation
   amplitudes for sequentially activated excitation coils and SQUID-like sensors.
2. Identifiability from the singular-value spectrum of `L` for different coil counts,
   sensor counts and sensor placements, summarised as an effective rank at a stated
   noise level and mass scale.
3. Noise-weighted non-negative Tikhonov reconstruction on held-out phantoms, as a
   function of the measurement budget (coils x sensors).
4. A two-environment (bilinear) extension in which each voxel holds particles in two
   relaxation classes (two viscosities, or bound vs free). It asks whether mass and
   environment fraction can be separated, using Jacobian singular values,
   Cramer-Rao bounds and a profile likelihood.

Everything here is simulation. No hardware data are used, and no result is a claim
about a real MRXI system. Every parameter is either taken from a cited source or
labelled as an assumption; the full provenance table, derivations, seeds and run
record are in [docs/EVIDENCE.md](docs/EVIDENCE.md).

## Sources

* **[W12]** Wiekhorst F, Steinhoff U, Eberbeck D, Trahms L. Magnetorelaxometry
  assisting biomedical applications of magnetic nanoparticles. *Pharm Res*
  29(5):1189-1202, 2012. doi:10.1007/s11095-011-0630-3. Relaxation physics (Eqs. 4-7,
  10-13), protocol, noise and detection figures.
* **[L14]** Liebl M, Steinhoff U, Wiekhorst F, Haueisen J, Trahms L. Quantitative
  imaging of magnetic nanoparticles by magnetorelaxometry with multiple excitation
  coils. *Phys Med Biol* 59(21):6607-6620, 2014. doi:10.1088/0031-9155/59/21/6607.
  Multi-coil principle (only the abstract was available).
* **[S22]** Schier P, Liebl M, Steinhoff U, Wiekhorst F, Baumgarten D, et al.
  Experimental demonstration of improved magnetorelaxometry imaging performance using
  optimized coil configurations. *Med Phys* 49:3361-3374, 2022. doi:10.1002/mp.15594.
  Coil, sensor and protocol geometry, and the system-matrix formulation.

## Model

### Geometry (after S22)

* Region of interest: 10 x 10 x 5 voxels of 1.2 cm (12 x 12 x 6 cm), 500 unknowns.
  A filled voxel holds 6.37 mg Fe [S22].
* Excitation: double-sided printed spiral coils of 2 cm diameter, 3 mm from the ROI,
  on the -y, +y, -z and +z faces, driven with 1 A for 1 s, one at a time [S22]. Each
  spiral is modelled as 14 concentric loops per PCB face (28 turns in total) from the
  S22 wire pitch; the inner radius is an assumption.
* Sensors: single-axis magnetometers on a 20 cm disc placed 5 cm above the top
  coil plane [S22]. The in-plane pattern (Vogel spiral) is an assumption; vector
  sensors and a second layer are compared as placement variants.

### Linear forward model

Activation $a$ (one coil) produces a field $\mathbf B_a(\mathbf r)$, computed exactly
for circular loops with complete elliptic integrals. In the low-field regime the
relaxing moment of voxel $v$ with iron mass $c_v$ is aligned with the local field:

$$\mathbf m_v^{a} = \chi_r\, c_v\, \mathbf B_a(\mathbf r_v).$$

The sensor $s$ at $\mathbf r_s$ with sensitive axis $\mathbf n_s$ records the dipole
field [W12 Eq. 12-13]:

$$b_{a,s} = \sum_v \mathbf n_s^{\top} \mathbf G(\mathbf r_s, \mathbf r_v)\, \mathbf m_v^{a},
\qquad
\mathbf G(\mathbf r_s,\mathbf r_v) = \frac{\mu_0}{4\pi}\left(\frac{3\mathbf R\mathbf R^{\top}}{|\mathbf R|^5} - \frac{\mathbf I}{|\mathbf R|^3}\right),\ \mathbf R = \mathbf r_s - \mathbf r_v .$$

Stacking all activations gives $\mathbf b = \mathbf L \mathbf c$ with

$$L_{(a,s),v} = \chi_r\, \mathbf n_s^{\top}\mathbf G(\mathbf r_s,\mathbf r_v)\,\mathbf B_a(\mathbf r_v),$$

which is the system matrix of S22 Eq. (1)-(2). The scale factor
$\chi_r \approx 1.07\times10^{3}\ \mathrm{A\,m^2\,kg^{-1}\,T^{-1}}$ (relaxation-amplitude
moment per kg Fe per tesla of magnetising field) is derived from the W12 detection
figure: about 200 ng Fe gives about 1 pT at about 40 mm after about 1.5 mT magnetisation.
With these values one filled cube gives up to 1.96 nT on its strongest channel. The
largest coil field at any voxel centre is 0.33 mT, so the Langevin argument stays at
or below 0.17 and the linear magnetisation assumption holds to better than 1%.

### Identifiability measure

With white noise of standard deviation $\sigma$ per amplitude and
$\mathbf L = \mathbf U \mathbf S \mathbf V^{\top}$, a mass pattern of Euclidean size
$\delta$ along $\mathbf v_i$ lifts the data above the noise when
$s_i \delta / \sigma \ge 1$. The effective rank is

$$r_{\mathrm{eff}}(\sigma, \delta) = \#\{\, i : s_i \delta/\sigma \ge 1 \,\},$$

and $\sigma / s_i$ is the smallest mass resolvable in mode $i$.

### Reconstruction

$$\hat{\mathbf c} = \arg\min_{\mathbf c \ge 0}\ \|\mathbf W(\mathbf L\mathbf c - \mathbf b)\|_2^2 + \lambda\|\mathbf c\|_2^2,
\qquad \mathbf W = \sigma^{-1}\mathbf I,\quad \lambda = \alpha\, s_{\max}(\mathbf W\mathbf L)^2,$$

solved exactly as NNLS on the stacked system. $\alpha$ is chosen from
$10^{-16},\dots,10^{-3}$ on 16 training phantoms and then frozen for 50 held-out
phantoms (1 to 4 single-voxel sources, at least two voxels apart, 0.5 to 1.5 x 6.37 mg).
To avoid the inverse crime, the data are generated with a 4 x 4 x 4 quadrature over
each voxel. Reconstruction uses either the point-voxel model (q = 1) or a 3 x 3 x 3
model (q = 3).

### Two-environment (bilinear) extension

Each voxel holds mass $c_v$, with fraction $\beta_v$ in environment 1. The time
series after switch-off (150 us dead time, 2 s at 1 kHz [S22]) on channel $(a,s)$ is

$$D_{(a,s)}(t) = \sum_v L_{(a,s),v}\, c_v\big[\beta_v\varphi_1(t) + (1-\beta_v)\varphi_2(t)\big] + o_{(a,s)} + e,$$

with an unknown SQUID offset $o$ per channel, as in W12 Eq. 17. The class curves
$\varphi_k$ come from W12 Eqs. 4-7 and 10-11: Neel and Brownian times combined into
$\tau_{\mathrm{eff}}$, a log-normal core-size distribution, the low-field moment
weight $V^2$ and the magnetisation factor $1 - e^{-t_{\mathrm{mag}}/\tau}$. The model is
bilinear in $(c, \beta)$, but in $k_{v1} = c_v\beta_v$, $k_{v2} = c_v(1-\beta_v)$ it is
linear. Projecting out the offsets and taking the thin QR factorisation
$\mathbf P\boldsymbol\Phi = \mathbf Q\mathbf R$ gives a sufficient statistic with

$$\mathbf y = (\mathbf L \otimes \mathbf R)\,\mathbf k + \mathbf e',$$

so the Jacobian singular values are exactly $s_i(\mathbf L)\, s_j(\mathbf R)/\sigma_t$.
Environment directions are the mass modes of $\mathbf L$ scaled by the
**environment penalty** $s_2(\mathbf R)/s_1(\mathbf R)$. With amplitude-only data
(S22 protocol), each channel carries a single number $a_1 k_{v1} + a_2 k_{v2}$, so
mass and environment are exactly non-identifiable from amplitudes alone.

## Results

All numbers come from `results/*.json`. The reference setup has 32 coils and 64
z-sensors (2048 amplitudes), with amplitude noise $\sigma = 1$ pT.

### 1. Identifiability (singular values of L)

![spectra](figures/fig1_spectra.png)

Effective rank out of 500 voxels at $\sigma = 1$ pT:

| Setup | rows | cond(L) | $r_{\mathrm{eff}}$, 6.37 mg | 1 mg | 0.1 mg |
|---|---:|---:|---:|---:|---:|
| 4 coils, 64 sensors | 256 | 4.3e6 | 116 | 72 | 32 |
| 8 coils, 64 sensors | 512 | 6.9e9 | 193 | 124 | 62 |
| 16 coils, 64 sensors | 1024 | 2.6e7 | 289 | 199 | 106 |
| **32 coils, 64 sensors** | 2048 | 1.7e6 | **388** | **298** | **172** |
| 64 coils, 64 sensors | 4096 | 2.9e5 | 445 | 363 | 233 |
| homogeneous 1 mT (z), 64 sensors | 64 | 2.8e3 | 64 | 64 | 60 |
| homogeneous 1 mT (x, y, z), 64 sensors | 192 | 6.9e7 | 135 | 106 | 71 |
| 32 coils, 4 sensors | 128 | 4.5e2 | 128 | 126 | 88 |
| 32 coils, 16 sensors | 512 | 5.6e7 | 332 | 251 | 136 |
| 32 coils, 36 sensors | 1152 | 2.0e6 | 375 | 282 | 152 |
| 32 coils, 256 sensors | 8192 | 1.6e6 | 419 | 333 | 217 |
| 32 coils, 21 vector sensors (63 ch) | 2016 | 1.4e6 | 388 | 294 | 158 |
| 32 coils, 2 x 32 z sensors, 4 cm apart | 2048 | 2.1e6 | 375 | 282 | 150 |
| 32 coils, 64 sensors, 2 cm gap | 2048 | 4.2e5 | 471 | 408 | 281 |
| 32 coils, 64 sensors, 10 cm gap | 2048 | 1.7e7 | 270 | 191 | 96 |

* **Coils add information faster than sensors.** Going from 4 to 64 coils raises
  $r_{\mathrm{eff}}(6.37\ \mathrm{mg})$ from 116 to 445. With 32 coils, going from 36
  to 256 sensors adds only 44 modes (375 to 419).
* A single homogeneous magnetisation cannot exceed the sensor count (64 of 500), as
  expected: it carries no spatial encoding beyond what the sensor array sees.
* Sensor stand-off matters about as much as doubling the coil count: 2 cm gap gives
  471 and 10 cm gives 270, against 388 at 5 cm.
* Vector sensors and a second sensor layer did not help at equal channel count in this
  geometry.
* The 8-coil layout (2 coils per face) is worse conditioned than the 4-coil layout,
  because its symmetric placement leaves near-null combinations. The condition number
  alone is therefore a poor summary; the effective rank at a stated noise level is more
  informative.

![effective rank vs noise](figures/fig2_effective_rank.png)

**Model error limits identifiability before noise does.** The point-voxel model
differs from the 4 x 4 x 4 quadrature model by 9.5% (relative Frobenius norm), which
corresponds to about 2.0 pT rms per channel on the test phantoms, twice the 1 pT
noise. A 3 x 3 x 3 model reduces this to 0.59% (0.09 pT rms). Under the point model,
the realistic operating point is therefore closer to the 3 pT column of the noise
sweep (32 x 64: $r_{\mathrm{eff}} = 335$) than to the 1 pT column.

### 2. Reconstruction vs measurement budget

![reconstruction vs budget](figures/fig3_recon_budget.png)

Median (90th percentile) over 50 held-out phantoms at $\sigma = 1$ pT:

| Coils x sensors | budget | model | total-mass error | relative L2 | centroid loc. error | peak voxel error |
|---|---:|---|---:|---:|---:|---:|
| 4 x 64 | 256 | q = 3 | 58% (147%) | 0.64 | 15.1 mm | 6.4 mm |
| 16 x 16 | 256 | q = 3 | 52% (120%) | 0.27 | 11.8 mm | 0 mm |
| 8 x 128 | 1024 | q = 3 | 33% (72%) | 0.29 | 7.4 mm | 0 mm |
| 64 x 16 | 1024 | q = 3 | 14% (29%) | 0.08 | 4.4 mm | 0 mm |
| 32 x 64 | 2048 | q = 1 | 20.5% (62%) | 0.18 | 5.2 mm | 0 mm |
| 32 x 64 | 2048 | q = 3 | 10.5% (22%) | 0.05 | 3.3 mm | 0 mm |
| 64 x 64 | 4096 | q = 3 | 6.9% (17%) | 0.04 | 2.3 mm | 0 mm |
| 64 x 128 | 8192 | q = 3 | 5.1% (10.5%) | 0.03 | 1.8 mm | 0 mm |

* At a fixed budget, more coils beat more sensors. At 1024 amplitudes, 64 coils x 16
  sensors gives a 14% total-mass error, against 33% for 8 coils x 128 sensors.
* With 16 or more coils and a budget of at least 256, the voxel holding the most
  reconstructed mass is the true source voxel in the median case. Most of the
  centroid error comes from low-level mass spread into neighbouring voxels.
* The total-mass error is **always positive** (median signed error equals median
  absolute error in every configuration). Non-negativity rectifies noise into small
  positive "ghost" masses spread over many voxels. This is a noise effect: with the
  matched (inverse-crime) model it is still +9.6% at 1 pT and +1.0% at 0.1 pT.
* The selected Tikhonov weight sits at the lower grid edge ($\alpha = 10^{-16}$) for
  every 32- and 64-coil configuration at 1 pT, and for the q = 3 model from
  16 coils x 36 sensors upward. In this regime the non-negativity constraint does the
  regularising, and Tikhonov adds nothing measurable to the relative L2 error.

Noise sweep at 32 x 64 (median total-mass error / centroid localisation error):

| $\sigma$ per amplitude | point model (q = 1) | q = 3 model | matched model (reference) |
|---:|---:|---:|---:|
| 0.1 pT | 11.9% / 2.0 mm | 1.7% / 0.6 mm | 1.0% / 0.4 mm |
| 1 pT | 20.5% / 5.2 mm | 10.5% / 3.3 mm | 9.6% / 3.2 mm |
| 3 pT | 37.5% / 9.1 mm | 28.9% / 8.0 mm | 28.6% / 7.9 mm |
| 10 pT | 97% / 16.8 mm | 91% / 16.6 mm | 91% / 16.6 mm |
| 100 pT | 489% / 27.7 mm | 485% / 27.5 mm | 484% / 27.4 mm |

![reconstruction vs noise](figures/fig4_recon_noise.png)

With the point-voxel model, total-mass error does not fall below about 12% however low
the noise, because model error dominates. At 10 pT, the amplitude W12 quotes as
detectable in the 304-channel open-door protocol, quantification fails in this
geometry.

### 3. Mass and environment separation

![environment](figures/fig5_environment.png)

Six class pairs were studied. "Free single particles" uses $d_h = d_c + 20$ nm in water;
the others use $d_h = 200$ nm. The table reports the offset-projected class-curve
singular values, the environment penalty, and the known-support Cramer-Rao bound on
$\beta$ (median over the sources of 50 phantoms, $\beta \sim U(0.2, 0.8)$, 32 x 64).
SNR is the peak per-sample signal of one 6.37 mg cube divided by $\sigma_t$.

| Environment pair | $s_1(\mathbf R), s_2(\mathbf R)$ | penalty | cos angle | CRLB std $\beta$ at SNR 196 | at SNR 20 | sources with std $\beta < 0.1$ at SNR 20 |
|---|---|---:|---:|---:|---:|---:|
| immobilised vs free single particles (water) | 19.1, 0.49 | 0.026 | 0.25 | 0.029 | 0.29 | 21% |
| immobilised vs 10 mPa s | 48.0, 11.3 | 0.235 | 0.78 | 0.0017 | 0.017 | 98% |
| 1 vs 10 mPa s | 47.0, 13.9 | 0.295 | 0.62 | 0.0014 | 0.014 | 99% |
| 1 vs 5 mPa s | 37.2, 10.6 | 0.284 | 0.77 | 0.0019 | 0.019 | 96% |
| 1 vs 2 mPa s | 29.5, 4.52 | 0.154 | 0.95 | 0.0046 | 0.046 | 83% |
| 1 vs 1.5 mPa s | 27.8, 2.56 | 0.092 | 0.98 | 0.0083 | 0.083 | 63% |

At SNR 2, the fraction of sources with std $\beta < 0.1$ drops to between 0% and 40%
in every scenario.

**Where separation works.** If the two relaxation curves are known exactly and the
full time series is used, mass and environment fraction are separable at moderate SNR.
Joint reconstruction on the full grid with unknown support (20 held-out phantoms,
q = 3 model, q = 4 data) gives:

| Pair | $\sigma_t$ | total-mass error | $|\hat\beta - \beta|$ | centroid loc. error |
|---|---:|---:|---:|---:|
| immobilised vs 10 mPa s | 1 pT | 1.3% | 0.002 | 0.46 mm |
| immobilised vs 10 mPa s | 10 pT | 7.0% | 0.014 | 2.7 mm |
| 1 vs 2 mPa s | 1 pT | 1.4% | 0.002 | 0.47 mm |
| 1 vs 2 mPa s | 10 pT | 8.8% | 0.014 | 3.3 mm |

These errors are lower than the amplitude-only reconstruction at the same numerical
noise because the time series holds 2000 samples per channel. For the immobilised
reference class, per-sample noise $\sigma_t$ is equivalent to amplitude noise
$\sigma_t / 19.1$. The two noise levels are therefore not interchangeable.

A profile likelihood over an unknown second viscosity ($\eta_1 = 1$ mPa s known,
single phantom, matched geometry) recovers $\eta_2$. At $\sigma_t = 100$ pT the 95%
interval is [1.81, 2.66] mPa s for a true 2 mPa s and [9.70, 10.53] mPa s for a true
10 mPa s. At 1 pT the interval is narrower than the 2.8% grid step.

**Where separation fails (the honest limits).**

* **Amplitude-only data cannot separate the classes.** In addition, with
  $d_h = 200$ nm, both the 1 and 2 mPa s classes have essentially zero amplitude in the
  S22 window (0.1 to 1.1 s): these particles relax before the first amplitude sample.
* **Free single particles depend on the dead time.** Their signal sits in the first
  few samples. The median CRLB std of $\beta$ at $\sigma_t = 1$ pT is 0.003 at 150 us
  dead time, 0.007 at 200 us, 0.16 at 400 us (the W12 18-channel value) and 91 at 1 ms,
  where the environment is not identifiable.
* **Class-curve error dominates noise.** With data from perturbed particle parameters
  and reconstruction using the nominal curves (known support, matched geometry, 1 pT),
  the bias is:

  | Pair | $d_h$ +5% | core size spread +10% | $\tau_0$ x 2 |
  |---|---|---|---|
  | immobilised vs 10 mPa s | $\beta$ +0.033, mass +7.7% | $\beta$ -0.044, mass +13.4% | $\beta$ -0.001, mass +0.5% |
  | 1 vs 10 mPa s | $\beta$ -0.057, mass +0.2% | $\beta$ -0.029, mass +22.2% | $\beta$ -0.004, mass +0.6% |
  | 1 vs 2 mPa s | $\beta$ -0.215, mass -0.2% | $\beta$ -0.048, mass +22.2% | $\beta$ -0.008, mass +0.5% |

  A 5% error in hydrodynamic size biases the 1 vs 2 mPa s fraction by 0.22, about 470
  times its median CRLB at the same noise (0.00046). In practice, separation is limited by how well the relaxation curves
  are known, not by sensor noise.
* **Geometric model error mostly affects mass, not $\beta$.** With the point-voxel
  model (known support, 1 pT), the mass rms error is 5.3% while the $\beta$ rms error is
  0.005. Both classes share the same $\mathbf L$, so geometric error largely cancels in
  the fraction.

## Limitations

* Simulation only. The geometry follows S22, but the sensor layout, spiral inner
  radius, size distribution width, $\tau_0$, $d_h$ and the second viscosity are
  assumptions. L14 was available only as an abstract.
* $\chi_r$ is an order-of-magnitude calibration from a detection-limit statement, not a
  measured value. All mass-resolution numbers scale as $\sigma/\chi_r$.
* Linear magnetisation (low field), point dipoles per quadrature point, and no
  field-dependent relaxation times during magnetisation. Particle interactions and
  multicore effects are ignored.
* Noise is white, Gaussian and independent. Environmental interference, coil-induced
  artefacts, SQUID transients and drifts other than a constant offset are not modelled.
  The reference 1 pT is an assumption anchored to W12.
* Phantoms are single-voxel point-like sources on the reconstruction grid. Extended or
  smooth distributions were not tested.
* The environment study assumes both class curves are known exactly, apart from the
  explicit mismatch test. The profile analysis uses one phantom.
* Regularisation weights are chosen per configuration from training phantoms, using the
  ground truth. No data-driven rule (such as the discrepancy principle) was evaluated.

## Reproduce

```bash
uv sync
uv run pytest -q                     # 19 tests, about 10 s, no network or GPU
uv run python scripts/run_all.py     # about 21 min on one CPU
```

## Layout

```
src/mrxi_id/      params (with provenance), fields, geometry, forward, relaxation,
                  identifiability, recon, environment, phantoms
scripts/run_all.py
tests/            analytic dipole and loop checks, Biot-Savart comparison,
                  hand-computed L entry, noise-free reconstruction,
                  Kronecker and offset-profile identities, CRLB vs Monte Carlo
results/          JSON outputs, singular values, run log
figures/          fig1 to fig5
docs/EVIDENCE.md  audit record
```
