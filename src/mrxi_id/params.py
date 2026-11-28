"""Physical and setup parameters, each tagged with its provenance.

Source keys
-----------
W12  Wiekhorst F, Steinhoff U, Eberbeck D, Trahms L. Magnetorelaxometry assisting
     biomedical applications of magnetic nanoparticles. Pharm Res 29(5):1189-1202
     (2012). doi:10.1007/s11095-011-0630-3. Open full text (PMC3332344) was read.
L14  Liebl M, Steinhoff U, Wiekhorst F, Haueisen J, Trahms L. Quantitative imaging
     of magnetic nanoparticles by magnetorelaxometry with multiple excitation coils.
     Phys Med Biol 59(21):6607-6620 (2014). doi:10.1088/0031-9155/59/21/6607.
     Only the abstract was available (PMID 25321617).
S22  Schier P, Liebl M, Steinhoff U, Wiekhorst F, Baumgarten D, et al. Experimental
     demonstration of improved magnetorelaxometry imaging performance using
     optimized coil configurations. Med Phys 49:3361-3374 (2022).
     doi:10.1002/mp.15594. Open full text (PMC9311073) was read. Used only for
     setup geometry that L14's abstract does not report.
DER  Derived in this repository from cited values (derivation in docs/EVIDENCE.md).
ASM  Assumption made for this simulation; not taken from a source.
"""

from __future__ import annotations

import math

MU0 = 4e-7 * math.pi  # vacuum permeability, V s/(A m)  [W12, below Eq. 12]
KB = 1.380649e-23  # Boltzmann constant, J/K (CODATA exact)

# ---------------------------------------------------------------- particles
T_KELVIN = 290.0  # [W12, Fig. 2 caption]
K_ANIS = 1.0e4  # effective anisotropy, J/m^3  [W12, Fig. 1-2 captions]
ETA_WATER = 1.0e-3  # carrier viscosity, Pa s  [W12, Fig. 2 caption]
TAU0 = 1.0e-9  # Neel attempt time, s  [ASM, inside the 1e-12..1e-8 s range of W12 Eq. 4]
CORE_MEDIAN_D = 20e-9  # core diameter, m  [S22 reports mean core diameter 20 nm; used as median: ASM]
CORE_SIGMA_LN = 0.2  # log-normal width of core diameter  [ASM]
SHELL_THICKNESS = 10e-9  # nonmagnetic shell, m  [W12 Fig. 1 illustrates 5 and 10 nm shells; choice ASM]

# ---------------------------------------------------------------- MRX protocol
T_MAG = 1.0  # magnetising duration, s  [W12 Fig. 3; S22 Sec. 2.5]
T_DEAD = 150e-6  # SQUID recovery dead time, s  [S22 Sec. 2.5]
T_REC = 2.0  # recording window, s  [S22 Sec. 2.5]
F_SAMPLE = 1000.0  # sampling rate, Hz  [S22 Sec. 2.5]
T_AMP = (0.1, 1.1)  # amplitude b = B(t1) - B(t2), s  [S22 Sec. 2.5]

# ---------------------------------------------------------------- geometry (S22 cuboidal setup)
VOXEL_EDGE = 0.012  # m  [S22: 1.2 cm gypsum cubes, 10 x 10 x 5 voxels]
GRID_SHAPE = (10, 10, 5)  # [S22 Fig. 1]
CUBE_FE_MASS = 6.37e-6  # kg Fe per filled cube  [S22 Sec. 2.4]
COIL_STANDOFF = 0.003  # coil plane to ROI, m  [S22 Sec. 2.2]
PCB_THICKNESS = 0.0016  # m; spirals on both PCB faces  [S22 Sec. 2.3.1]
COIL_RADIUS = 0.010  # m (2 cm diameter regular cuboidal coils)  [S22 Sec. 4]
COIL_CURRENT = 1.0  # A  [S22 Sec. 2.5, "approximately 1 A"]
WIRE_PITCH = 0.25e-3 + 0.4e-3  # wire width + wire gap, m  [S22 Sec. 2.3.1]
SPIRAL_INNER_FRAC = 0.1  # innermost turn radius / outer radius  [ASM]
SENSOR_GAP = 0.05  # lowest sensor plane above top PCB, m  [S22 "roughly 5 cm"]
SENSOR_DISC_DIAMETER = 0.20  # m  [S22 "outer diameters of approximately 20 cm"]
N_COILS_REF = 32  # [S22]
HOMOGENEOUS_B = 1.0e-3  # T; Helmholtz magnetisation of the PTB 304-channel setup  [W12]

# ---------------------------------------------------------------- calibration of the linear model
# Relaxation moment per unit Fe mass per unit magnetising flux density (A m^2 / (kg T)).
# DER from W12: ~200 ng Fe "safely detected" with the single-channel device at a
# sample-sensor distance of "about 40 mm", where amplitudes "down to 1 pT" are
# identified, typical magnetising field "about 1.5 mT". On-axis dipole (W12 Eq. 14):
#   m = 2 pi z^3 dB / mu0;  chi_r = m / (mass * B_mag).
DET_MASS = 200e-12  # kg  [W12]
DET_DISTANCE = 0.040  # m  [W12]
DET_DB = 1e-12  # T  [W12]
DET_BMAG = 1.5e-3  # T  [W12 Fig. 3 caption]
CHI_R = 2 * math.pi * DET_DISTANCE**3 * DET_DB / (MU0 * DET_MASS * DET_BMAG)  # [DER] ~1.07e3

# ---------------------------------------------------------------- noise
# W12: PTB SQUID noise floor 1.5 fT/sqrt(Hz); amplitudes down to ~1 pT safely
# identified (1- and 18-channel devices); ~10 pT for the 304-channel open-door protocol.
SIGMA_B_REF = 1e-12  # T, std of one relaxation amplitude  [ASM anchored to the W12 1 pT figure]
SIGMA_GRID = (1e-13, 3e-13, 1e-12, 3e-12, 1e-11, 3e-11, 1e-10)  # sweep  [ASM]
