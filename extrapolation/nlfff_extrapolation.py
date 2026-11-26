#!/usr/bin/env python3
"""
Nonlinear force-free field (NLFFF) extrapolation by the optimisation method
===========================================================================

Usage:   python nlfff_extrapolation.py [config.ini]

All parameters are read from config.ini in the current directory (or from the file
given as the argument). The values set below in the code are only defaults for
entries missing in the configuration.

Input:   B0.fits      vector magnetogram in G, axes (NX, NY, 3) in the FITS sense,
                      components 0 = Bx, 1 = By, 2 = Bz, slices in image convention
Output:  Bnlfff.fits  extrapolated field, cropped to the size of B0.fits
         Bpot.fits    potential field of the same (cropped) cube
         log.txt      progress of the computation, quality metrics and energies in J

The output FITS files have the format read by plot_3D_field.py: array (3, Y, X, Z),
components in the order (By, Bx, Bz), stored with the opposite sign.

Method (see README.md for the full description and references)
-----------------------------------------------------------------
The functional

  L = h^3 sum w g(z) |J x B|^2 / B^2                    (force-free term L1)
    + L2_WEIGHT h^3 sum w (div B)^2                     (solenoidality L2)
    + L3_WEIGHT sum_{z=0} mask |B - B_obs|^2 / n_ave    (data term L3)

is minimised on a multigrid by steepest descent with an adaptive step (Wheatland,
Sturrock & Roumeliotis 2000; Wiegelmann 2004). w is 1 in the physical domain and
decreases with a cosine profile to 0 in a buffer layer of ND points at the sides and
top; g(z) reduces the weight of L1 in the lowest layer (L1_LAYER_MM, L1_LAYER_BOTTOM).
Derivatives are second-order centred differences inside and one-sided second-order
differences at the edges. The code uses the exact gradient of the discrete functional,
including the transposed difference stencils at the boundaries, the weight function and
the data term. The free variables are the interior points and the tangential
components of the bottom layer; Bz at z = 0 is fixed to the magnetogram, the side and
top faces keep the initial (potential) field. The step is multiplied by 1.01 after an
accepted step and halved after a rejected one.

Magnetogram padding (PAD): the magnetogram is padded on each side; the edge values of
the data are tapered to zero with a cosine profile and the net Bz flux is balanced by
a compensating ring in the padding. The observed data are not modified and the L3 mask
is zero in the padding. Results and diagnostics refer to the cube cropped back to the
size of the data. Optional (off by default): flux balancing by rescaling and the
preprocessing of Wiegelmann, Inhester & Sakurai (2006).

Initial field: the potential field of the coarsest level from the Green's function,
converted by a Neumann problem into a potential field with Bz at z = 0 equal to the
magnetogram and zero net flux through the closed boundary.

Solenoidal projection (PROJECTION): B_s = B - grad psi, lap psi = div B, d psi/dn = 0.
The normal boundary component is preserved, so B_s has the same potential field and
E(B_s) >= E(B_pot) (Thomson's theorem).

Potential field Bpot: grad phi, lap phi = 0, d phi/dn = B.n of the final field on all
six faces, so that E = E_pot + E_J for a solenoidal field (Valori et al. 2013).

Backends: BACKEND = 'numba' evaluates the functional and its gradient point by point in
two passes over the grid, in parallel over N_THREADS threads, with deterministic sums.
BACKEND = 'numpy' is a single-thread reference implementation of the same formulae.

Checkpoints: every run writes to its own directory nlfff_checkpoints/run_YYYYMMDD_HHMMSS/
the cleaned magnetogram, the result of every level and, within a level, an intermediate
state every CHECKPOINT_EVERY_S seconds. To resume, set [checkpoints] resume to the run
directory and start the script again; the log is then appended to log.txt.
"""

import configparser
import os
import re
import sys
import time

import numpy as np
from astropy.io import fits
from scipy.fft import dctn, idctn, irfft2, next_fast_len, rfft2

try:                                   # parallel kernel (Numba, part of Anaconda)
    import numba
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

# ---------------------------------------------------------------------------
# Configuration: default values. They are overridden by config.ini in the current
# directory at start-up (see load_config); another file can be given as an argument.
# ---------------------------------------------------------------------------
CONFIG_FILE = 'config.ini'
PAD = 32                         # magnetogram padding on each side (points of the finest grid)
DIAG_ND = 40                     # margin of the diagnostic inner region in the cropped cube (points)
INPUT_FILE = 'B0.fits'
OUTPUT_FILE = 'Bnlfff.fits'
POTENTIAL_FILE = 'Bpot.fits'
LOG_FILE = 'log.txt'
INPUT_IMAGE_CONVENTION = True    # slices of B0.fits stored as [y, x]
OUTPUT_DTYPE = np.float32

NZ = 384                         # number of layers above the magnetogram
ND = 40                          # boundary (buffer) layer at sides and top, finest level
N_LEVELS = 4                     # multigrid 768 -> 384 -> 192 -> 96
MAXIT = 10000                    # max. number of iterations per level
L2_WEIGHT = 1.0                  # weight of the L2 term (solenoidality; 1 by default)
# Height-dependent weight of the force-free term L1: w_a(z) = w(x,y,z) * g(z), where g
# increases with a cosine profile from L1_LAYER_BOTTOM at z = 0 to 1 at L1_LAYER_MM. In the
# lowest (photospheric/chromospheric) layer force-freeness is enforced less, while div B = 0
# (L2) and the data term (L3) keep full weight. L1_LAYER_MM = 0 switches this off.
L1_LAYER_MM = 0.0                # thickness of the transition layer [Mm]
L1_LAYER_BOTTOM = 0.0            # relative weight of L1 at z = 0 (0 to 1)
L3_WEIGHT = 1.0                  # weight of the L3 term (1 by default)
MASK_MODE = 'ones'               # 'ones' or 'transverse' (|B_t| / max|B_t|)

STOP_AFTER_LEVEL = None          # e.g. 2 = stop after level 2 (quick tests), None = all levels

# Projection onto a solenoidal field: B -> B - grad psi, lap psi = div B, d psi/dn = 0
#   'off'      no projection
#   'diagnose' projection is computed, saved and evaluated; the next level continues from the raw field
#   'apply'    the next level and the output Bnlfff.fits use the projected field
#   'final'    optimisation as with 'off'; projection only after the last level, and Bnlfff.fits,
#              Bpot.fits are the projected field and its potential field
PROJECTION = 'diagnose'
PROJECTION_MODES = ('off', 'diagnose', 'apply', 'final')

FLUX_BALANCE = True
PREPROCESS = True
PREPRO_MU = (1.0, 1.0, 0.001, 0.01)   # mu1 force, mu2 torque, mu3 data, mu4 smoothness
PREPRO_MAXIT = 10000

# Computation
BACKEND = 'numba'                # 'numba' (parallel) or 'numpy' (reference, single thread)
N_THREADS = 32                   # number of threads for Numba and FFT
WORK_DTYPE = np.float32          # auxiliary arrays of the NumPy backend; B is always float64

# Checkpoints
CHECKPOINT_DIR = 'nlfff_checkpoints'
CHECKPOINT_EVERY_S = 6 * 3600    # intermediate checkpoint within a level (s); 0 = after every step
KEEP_PARTIALS = 3                # number of newest intermediate checkpoints kept per level (0 = all)
RESUME_RUN = None                # e.g. 'nlfff_checkpoints/run_20261013_175817' = resume this run
DIAG_STEP = 10                   # diagnostics and stationarity test every DIAG_STEP iterations

# Diagnostics
TRIM_BOTTOM = 2                  # metrics: number of excluded bottom layers
X_TARGET = (np.arange(768) - 384) / 256        # horizontal axis of plot_3D_field.py
L0_M = 7e7                       # 1 normalised length unit = 70 Mm
MU0 = 4e-7 * np.pi
GAUSS = 1e-4                     # 1 G in T


# ---------------------------------------------------------------------------
# Reading the configuration
# ---------------------------------------------------------------------------
# (section, key, global variable, type)
CONFIG_KEYS = [
    ('files', 'input', 'INPUT_FILE', 'str'),
    ('files', 'output', 'OUTPUT_FILE', 'str'),
    ('files', 'potential', 'POTENTIAL_FILE', 'str'),
    ('files', 'log', 'LOG_FILE', 'str'),
    ('files', 'image_convention', 'INPUT_IMAGE_CONVENTION', 'bool'),
    ('files', 'output_dtype', 'OUTPUT_DTYPE', 'dtype'),
    ('grid', 'nz', 'NZ', 'int'),
    ('grid', 'nd', 'ND', 'int'),
    ('grid', 'levels', 'N_LEVELS', 'int'),
    ('grid', 'maxit', 'MAXIT', 'int'),
    ('grid', 'stop_after_level', 'STOP_AFTER_LEVEL', 'optint'),
    ('functional', 'l2_weight', 'L2_WEIGHT', 'float'),
    ('functional', 'l3_weight', 'L3_WEIGHT', 'float'),
    ('functional', 'mask', 'MASK_MODE', 'str'),
    ('functional', 'l1_layer_mm', 'L1_LAYER_MM', 'float'),
    ('functional', 'l1_layer_bottom', 'L1_LAYER_BOTTOM', 'float'),
    ('magnetogram', 'padding', 'PAD', 'int'),
    ('magnetogram', 'flux_balance', 'FLUX_BALANCE', 'bool'),
    ('magnetogram', 'preprocess', 'PREPROCESS', 'bool'),
    ('magnetogram', 'prepro_mu', 'PREPRO_MU', 'floats'),
    ('magnetogram', 'prepro_maxit', 'PREPRO_MAXIT', 'int'),
    ('projection', 'mode', 'PROJECTION', 'str'),
    ('computation', 'backend', 'BACKEND', 'str'),
    ('computation', 'threads', 'N_THREADS', 'int'),
    ('computation', 'work_dtype', 'WORK_DTYPE', 'dtype'),
    ('computation', 'diag_step', 'DIAG_STEP', 'int'),
    ('checkpoints', 'directory', 'CHECKPOINT_DIR', 'str'),
    ('checkpoints', 'interval_s', 'CHECKPOINT_EVERY_S', 'float'),
    ('checkpoints', 'keep', 'KEEP_PARTIALS', 'int'),
    ('checkpoints', 'resume', 'RESUME_RUN', 'optstr'),
    ('diagnostics', 'trim_bottom', 'TRIM_BOTTOM', 'int'),
    ('diagnostics', 'margin', 'DIAG_ND', 'int'),
    ('physics', 'l0_m', 'L0_M', 'float'),
]


def load_config(path):
    """Read config.ini and override the corresponding global parameters. Missing keys
    keep their default values; unknown keys are reported."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file {path} not found.")
    cp = configparser.ConfigParser(inline_comment_prefixes=('#', ';'))
    cp.read(path, encoding='utf-8')
    g = globals()
    known = set()
    for sec, key, name, typ in CONFIG_KEYS:
        known.add((sec, key))
        if not cp.has_option(sec, key):
            continue
        raw = cp.get(sec, key).strip()
        if typ == 'str':
            val = raw
        elif typ == 'int':
            val = int(raw)
        elif typ == 'float':
            val = float(raw)
        elif typ == 'bool':
            val = cp.getboolean(sec, key)
        elif typ == 'optint':
            val = None if raw.lower() in ('', 'none') else int(raw)
        elif typ == 'optstr':
            val = None if raw.lower() in ('', 'none') else raw
        elif typ == 'floats':
            val = tuple(float(v) for v in raw.split(','))
        elif typ == 'dtype':
            val = {'float32': np.float32, 'float64': np.float64}[raw.lower()]
        g[name] = val
    unknown = [f"[{s}] {k}" for s in cp.sections() for k in cp[s] if (s, k) not in known]
    return unknown


# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------
class Log:
    def __init__(self, filename, append=False):
        self.f = open(filename, 'a' if append else 'w')

    def __call__(self, msg=''):
        print(msg)
        self.f.write(msg + '\n')
        self.f.flush()

    def close(self):
        self.f.close()


# ---------------------------------------------------------------------------
# Difference operators and their transposes
# ---------------------------------------------------------------------------
def ddx(f, h, axis):
    """Second-order centred differences inside, one-sided second order at the edges."""
    return np.gradient(f, h, axis=axis, edge_order=2)


def ddx_T(g, h, axis):
    """Transpose of ddx: sum g*ddx(f) = sum f*ddx_T(g) for any f."""
    g = np.moveaxis(g, axis, 0)
    out = np.zeros_like(g)
    c = 1.0 / (2.0 * h)
    out[2:] += c * g[1:-1]                 # rows i = 1..n-2: +c in column i+1
    out[:-2] -= c * g[1:-1]                #                   -c ve sloupci i-1
    out[0] -= 3 * c * g[0]                 # row 0: (-3, 4, -1) c
    out[1] += 4 * c * g[0]
    out[2] -= c * g[0]
    out[-1] += 3 * c * g[-1]               # row n-1: (3, -4, 1) c
    out[-2] -= 4 * c * g[-1]
    out[-3] += c * g[-1]
    return np.moveaxis(out, 0, axis)


def curl(A, h):
    out = np.empty(A.shape, dtype=WORK_DTYPE)
    out[0] = ddx(A[2], h, 1) - ddx(A[1], h, 2)
    out[1] = ddx(A[0], h, 2) - ddx(A[2], h, 0)
    out[2] = ddx(A[1], h, 0) - ddx(A[0], h, 1)
    return out


def curl_T(V, h):
    """Transpozice curl: Σ V·curl(B) = Σ B·curl_T(V)."""
    out = np.empty(V.shape, dtype=WORK_DTYPE)
    out[0] = ddx_T(V[1], h, 2) - ddx_T(V[2], h, 1)
    out[1] = ddx_T(V[2], h, 0) - ddx_T(V[0], h, 2)
    out[2] = ddx_T(V[0], h, 1) - ddx_T(V[1], h, 0)
    return out


def divergence(A, h):
    out = ddx(A[0], h, 0)
    out += ddx(A[1], h, 1)
    out += ddx(A[2], h, 2)
    return out.astype(WORK_DTYPE, copy=False)


def cross(A, B):
    out = np.empty(np.broadcast_shapes(A.shape, B.shape), dtype=WORK_DTYPE)
    out[0] = A[1] * B[2] - A[2] * B[1]
    out[1] = A[2] * B[0] - A[0] * B[2]
    out[2] = A[0] * B[1] - A[1] * B[0]
    return out


# ---------------------------------------------------------------------------
# Magnetogram: reading and cleaning
# ---------------------------------------------------------------------------
def read_magnetogram(filename, log):
    """Return the magnetogram (3, nx, ny) as [component, ix, iy] in G."""
    with fits.open(filename) as hdul:
        data = np.array(hdul[0].data, dtype=np.float64)
    if data.ndim != 3 or 3 not in (data.shape[0], data.shape[-1]):
        raise ValueError(f"{filename}: expected an array with 3 components, shape {data.shape}")
    if data.shape[0] != 3:                     # components as the last numpy axis
        data = np.moveaxis(data, -1, 0)
    if INPUT_IMAGE_CONVENTION:                 # [y, x] -> [x, y]
        data = np.transpose(data, (0, 2, 1))
    log(f"Magnetogram {filename}: nx = {data.shape[1]}, ny = {data.shape[2]}, "
        f"max|B| = {np.sqrt((data ** 2).sum(0)).max():.1f} G")
    return data


def balance_flux(Bm):
    """Positive Bz x (1 - eps), negative x (1 + eps), eps = sum Bz / sum |Bz|."""
    eps = float(Bm[2].sum() / np.abs(Bm[2]).sum())
    out = Bm.copy()
    out[2] = Bm[2] - eps * np.abs(Bm[2])
    return out, eps


def preprocess(Bm, log, mu=None, maxit=None):
    """ Wiegelmann, Inhester & Sakurai (2006). Bz is changed only by
    the terms L3 and L4, so the net flux of Bz is preserved."""
    # defaults read at call time, so that values from config.ini are used
    mu = PREPRO_MU if mu is None else mu
    maxit = PREPRO_MAXIT if maxit is None else maxit
    mu1, mu2, mu3, mu4 = mu
    nx, ny = Bm.shape[1:]
    Bave = float(np.sqrt((Bm ** 2).sum(axis=0)).mean())
    B = Bm / Bave
    Bobs = B.copy()
    x = (np.arange(nx) / (nx - 1))[:, None]
    y = (np.arange(ny) / (ny - 1))[None, :]
    dxdy = 1.0 / ((nx - 1) * (ny - 1))
    B2 = (B ** 2).sum(axis=0)
    Emag = float(B2.sum())
    ihelp = float((np.sqrt(x ** 2 + y ** 2) * B2).sum())

    def lap(f):
        return (np.roll(f, 1, 0) + np.roll(f, -1, 0) + np.roll(f, 1, 1)
                + np.roll(f, -1, 1) - 4.0 * f)

    def functional(B):
        Bx, By, Bz = B
        bt2 = Bx ** 2 + By ** 2
        t1 = np.array([(Bx * Bz).sum(), (By * Bz).sum(), (Bz ** 2 - bt2).sum()]) / Emag
        t2 = np.array([(x * (Bz ** 2 - bt2)).sum(), (y * (Bz ** 2 - bt2)).sum(),
                       (y * Bx * Bz - x * By * Bz).sum()]) / ihelp
        lapB = np.stack([lap(c) for c in B])
        parts = ((t1 ** 2).sum(), (t2 ** 2).sum(),
                 ((B - Bobs) ** 2).sum() / Emag, dxdy * (lapB ** 2).sum() / Emag)
        L = mu1 * parts[0] + mu2 * parts[1] + mu3 * parts[2] + mu4 * parts[3]
        return L, parts, t1, t2, lapB

    dt, oldL, dL, it = 0.1, None, 1.0, 0
    L0 = functional(B)[1]
    while it < maxit and dL > 1e-4 and dt > 1e-6:
        L, parts, t1, t2, lapB = functional(B)
        if oldL is not None:
            dL = (oldL - L) / L if L != 0 else 0.0
            if L > oldL:
                dt, dL = dt / 2.0, 1.0
            else:
                dt *= 1.01
        oldL = L
        Bx, By, Bz = B
        t4 = np.stack([2.0 * lap(c) for c in lapB])
        new = np.empty_like(B)
        new[0] = Bx + dt * (mu1 * (-2 * t1[0] * Bz + 4 * t1[2] * Bx) - 2 * mu3 * (Bx - Bobs[0])
                            - mu4 * t4[0]
                            + mu2 * (4 * t2[0] * x * Bx + 4 * t2[1] * y * Bx - 2 * t2[2] * y * Bz))
        new[1] = By + dt * (mu1 * (-2 * t1[1] * Bz + 4 * t1[2] * By) - 2 * mu3 * (By - Bobs[1])
                            - mu4 * t4[1]
                            + mu2 * (4 * t2[0] * x * By + 4 * t2[1] * y * By + 2 * t2[2] * x * Bz))
        new[2] = Bz + dt * (-2 * mu3 * (Bz - Bobs[2]) - mu4 * t4[2])
        B = new
        it += 1
    log(f"  preprocessing: {it} iterations; force {L0[0]:.2e} -> {parts[0]:.2e}, "
        f"moment {L0[1]:.2e} -> {parts[1]:.2e}, odchylka od dat {parts[2]:.2e}")
    return B * Bave


def downsample_magnetogram(Bm):
    """Average over 2x2 points."""
    B = Bm[:, :Bm.shape[1] // 2 * 2, :Bm.shape[2] // 2 * 2]
    return 0.25 * (B[:, 0::2, 0::2] + B[:, 1::2, 0::2] + B[:, 0::2, 1::2] + B[:, 1::2, 1::2])


def downsample_2d(a):
    """Average over 2x2 points for a 2D array (data mask)."""
    a = a[:a.shape[0] // 2 * 2, :a.shape[1] // 2 * 2]
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def make_mask(Bm, data_mask):
    """Weight of L3: 0 in the padding; in the data 1 ('ones') or |B_t|/max|B_t| ('transverse')."""
    if MASK_MODE == 'ones':
        return data_mask.copy()
    bt = np.sqrt(Bm[0] ** 2 + Bm[1] ** 2) * data_mask
    return bt / bt.max()


def pad_magnetogram(Bm, P):
    """
    Pad the magnetogram by P points on each side. The observed data are left
    unchanged. In the padding (d = distance from the edge of the data):
      B = E(x, y) * T(d)                 E = value at the nearest edge point of the data,
                                         T = 0.5 + 0.5 cos(π d / P) for d < P, otherwise 0
      Bz += c * sin^2(pi d / P)          compensating ring, c gives zero net flux
    The field joins the data continuously (including the first derivative of T) and
    decays to zero at the outer edge. Returns (padded magnetogram, data mask, info).
    """
    _, nx, ny = Bm.shape
    ix, iy = np.arange(nx + 2 * P) - P, np.arange(ny + 2 * P) - P
    cx, cy = np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1)
    ox = np.maximum(np.maximum(-ix, ix - (nx - 1)), 0)
    oy = np.maximum(np.maximum(-iy, iy - (ny - 1)), 0)
    d = np.sqrt(ox[:, None] ** 2.0 + oy[None, :] ** 2.0)
    taper = np.where(d >= P, 0.0, 0.5 + 0.5 * np.cos(np.pi * np.minimum(d, P) / P))
    ring = np.where((d > 0) & (d < P), np.sin(np.pi * d / P) ** 2, 0.0)

    Bp = Bm[:, cx[:, None], cy[None, :]] * taper[None]
    flux_data = float(Bm[2].sum())
    flux_abs = float(np.abs(Bm[2]).sum())
    c = -float(Bp[2].sum()) / float(ring.sum())
    Bp[2] += c * ring
    mask = (d == 0).astype(np.float64)
    info = dict(eps_data=flux_data / flux_abs, ring_G=c,
                max_pad_G=float(np.sqrt((Bp ** 2).sum(axis=0))[mask == 0].max()),
                net_after=float(Bp[2].sum()) / flux_abs)
    return Bp, mask, info


def crop_cube(B, p):
    """Remove p points of padding in both horizontal axes (array (3, nx, ny, ...))."""
    if p <= 0:
        return B
    return B[:, p:B.shape[1] - p, p:B.shape[2] - p]


# ---------------------------------------------------------------------------
# Potential fields and transfer between levels
# ---------------------------------------------------------------------------
def green_potential_field(bz, nz, z_offset=0.5):
    """Initial field, index units:
    φ = -1/(2π) Σ bz(x', y') / sqrt((x-x')² + (y-y')² + (z+0.5)²),  B = ∇φ."""
    nx, ny = bz.shape
    s = (next_fast_len(3 * nx - 2), next_fast_len(3 * ny - 2))
    bz_hat = rfft2(bz, s)
    d0 = np.arange(-(nx - 1), nx)[:, None]
    d1 = np.arange(-(ny - 1), ny)[None, :]
    phi = np.empty((nx, ny, nz))
    for iz in range(nz):
        kernel = -1.0 / (2.0 * np.pi * np.sqrt(d0 ** 2 + d1 ** 2 + (iz + z_offset) ** 2))
        phi[:, :, iz] = irfft2(bz_hat * rfft2(kernel, s), s)[nx - 1:2 * nx - 1, ny - 1:2 * ny - 1]
    return np.stack([ddx(phi, 1.0, a) for a in range(3)])


def _upsample_axis(a, axis):
    a = np.moveaxis(a, axis, 0)
    out = np.empty((2 * a.shape[0],) + a.shape[1:], dtype=a.dtype)
    out[0::2] = a
    out[1:-1:2] = 0.5 * (a[:-1] + a[1:])
    out[-1] = out[-2]
    return np.moveaxis(out, 0, axis)


def upsample_cube(B):
    """Grid doubling by linear interpolation."""
    for axis in (1, 2, 3):
        B = _upsample_axis(B, axis)
    return B


def neumann_potential_field(B, keep_bottom=False):
    """
    B_p = grad phi, lap phi = 0 (7-point Laplacian), d phi/dn = B.n on all six faces;
    direct solution with DCT-I, unit step. The residual net flux (non-zero because
    div B != 0) is subtracted uniformly from the normal components; with keep_bottom=True
    only at the sides and top, so that Bz at the bottom is preserved exactly.
    Returns (B_p, relative flux).
    """
    shape = B.shape[1:]
    w = [np.r_[0.5, np.ones(n - 2), 0.5] for n in shape]

    def face(axis, side):
        idx = [slice(None)] * 3
        idx[axis] = side
        return tuple(idx)

    flux = area = flux_abs = 0.0
    for a in range(3):
        o = [b for b in range(3) if b != a]
        ww = np.outer(w[o[0]], w[o[1]])
        lo, hi = B[a][face(a, 0)], B[a][face(a, -1)]
        flux += float((ww * (hi - lo)).sum())
        flux_abs += float((ww * (np.abs(hi) + np.abs(lo))).sum())
        area += (1.0 if (keep_bottom and a == 2) else 2.0) * float(ww.sum())
    c = flux / area

    f = np.zeros(shape)
    normal = []
    for a in range(3):
        c_lo = 0.0 if (keep_bottom and a == 2) else c
        lo, hi = B[a][face(a, 0)] + c_lo, B[a][face(a, -1)] - c
        f[face(a, 0)] += 2.0 * lo
        f[face(a, -1)] -= 2.0 * hi
        normal.append((lo, hi))
    F = dctn(f, type=1, overwrite_x=True, workers=N_THREADS)
    del f
    lam = [2.0 * np.cos(np.pi * np.arange(n) / (n - 1)) - 2.0 for n in shape]
    denom = lam[0][:, None, None] + lam[1][None, :, None] + lam[2][None, None, :]
    denom[0, 0, 0] = 1.0
    F /= denom
    del denom
    F[0, 0, 0] = 0.0
    phi = idctn(F, type=1, overwrite_x=True, workers=N_THREADS)
    del F
    Bp = np.empty_like(B)
    for a in range(3):
        Bp[a] = np.gradient(phi, axis=a)
        Bp[a][face(a, 0)], Bp[a][face(a, -1)] = normal[a]
    return Bp, flux / flux_abs


def solenoidal_projection(B):
    """
    Projection onto a solenoidal field: B_s = B - grad psi, where lap psi = div B
    (7-point Laplacian, DCT-I) and d psi/dn = 0 on all faces. The normal component of
    B on the boundary is unchanged, so B_s has the same potential field B_pot and
    Thomson's theorem E(B_s) >= E(B_pot) holds. Tangential components change, also at z = 0.
    The discrete div B_s is not exactly zero (compact Laplacian vs. centred
    differences); the residual is at the numerical floor of the potential field.
    """
    shape = B.shape[1:]
    s = ddx(B[0], 1.0, 0) + ddx(B[1], 1.0, 1) + ddx(B[2], 1.0, 2)
    S = dctn(s, type=1, overwrite_x=True, workers=N_THREADS)
    del s
    lam = [2.0 * np.cos(np.pi * np.arange(n) / (n - 1)) - 2.0 for n in shape]
    denom = lam[0][:, None, None] + lam[1][None, :, None] + lam[2][None, None, :]
    denom[0, 0, 0] = 1.0
    S /= denom
    del denom
    S[0, 0, 0] = 0.0
    psi = idctn(S, type=1, overwrite_x=True, workers=N_THREADS)
    del S
    Bs = B.copy()
    for a in range(3):
        g = np.gradient(psi, axis=a)
        g[_face(a, 0)] = 0.0             # d psi/dn = 0: normal component on the faces unchanged
        g[_face(a, -1)] = 0.0
        Bs[a] -= g
    return Bs


# ---------------------------------------------------------------------------
# Optimisation on one level: functional and its exact gradient
# ---------------------------------------------------------------------------
def weight_profiles(shape, nd):
    """1D profiles of the weight function w = p_x(x) p_y(y) p_z(z): cosine decrease over nd
    points at the sides and top."""
    profiles = []
    prof = 0.5 + 0.5 * np.cos(np.arange(nd) / max(nd - 1, 1) * np.pi)
    for axis, n in enumerate(shape):
        p = np.ones(n)
        if nd > 1:
            p[n - nd:] = prof
            if axis < 2:
                p[:nd] = prof[::-1]
        profiles.append(p)
    return profiles


def l1_height_profile(nz, dz_m):
    """g(z) for the weight of L1: L1_LAYER_BOTTOM at z = 0 -> 1 at L1_LAYER_MM (cosine)."""
    if L1_LAYER_MM <= 0 or dz_m is None:
        return np.ones(nz)
    z = np.arange(nz) * dz_m / 1e6                      # height in Mm
    ramp = np.where(z >= L1_LAYER_MM, 1.0, 0.5 - 0.5 * np.cos(np.pi * z / L1_LAYER_MM))
    return L1_LAYER_BOTTOM + (1.0 - L1_LAYER_BOTTOM) * ramp


def layer_top_index(nz, dz_m):
    """Index of the first layer above the transition layer (0 if switched off)."""
    if L1_LAYER_MM <= 0 or dz_m is None:
        return 0
    return min(int(np.ceil(L1_LAYER_MM * 1e6 / dz_m - 1e-9)), nz - 1)


def weight_function(shape, nd):
    px, py, pz = weight_profiles(shape, nd)
    return (px[:, None, None] * py[None, :, None] * pz[None, None, :]).astype(WORK_DTYPE)


def l3_term(B, F, Bobs, mask, nave, dV):
    """L3 and its contribution to F (bottom layer only; small 2D array)."""
    dB = B[:, :, :, 0] - Bobs
    L3 = L3_WEIGHT * float((mask * (dB ** 2).sum(axis=0)).sum()) / nave
    F[:, :, :, 0] -= (L3_WEIGHT * mask * dB / (nave * dV)).astype(F.dtype)
    return L3


class NumpyBackend:
    """Reference (single-thread) implementation in NumPy."""
    name = 'numpy (1 thread)'

    def __init__(self, shape, nd, h, Bobs, mask, nave, g1=None):
        self.w = weight_function(shape, nd)                         # weight of L2
        g1 = np.ones(shape[2]) if g1 is None else g1
        self.wa = (self.w * g1[None, None, :]).astype(WORK_DTYPE)   # weight of L1
        self.h, self.Bobs, self.mask, self.nave = h, Bobs, mask, nave

    def evaluate(self, B):
        """Return L, (L1, L2, L3) and F = -dL/dB / (2h^3) (exact gradient of the discrete L)."""
        w, h = self.wa, self.h
        B2 = (B[0] ** 2 + B[1] ** 2 + B[2] ** 2).astype(WORK_DTYPE)
        has_B = B2 > 0
        inv_B2 = np.where(has_B, 1.0 / np.where(has_B, B2, 1.0), 0.0).astype(WORK_DTYPE)
        del B2, has_B
        dV = h ** 3

        J = curl(B, h)
        omega = cross(J, B)                                   # J×B
        L1 = dV * float((w * (omega ** 2).sum(axis=0) * inv_B2).sum(dtype=np.float64))
        omega *= inv_B2                                       # Ω = J×B / B²
        F = (B * (omega ** 2).sum(axis=0)).astype(WORK_DTYPE)     # Ω² B
        F -= cross(omega, J)                                  # - Ω×J
        F *= w
        del J, inv_B2
        oxb = cross(omega, B)                                 # Ω×B
        del omega
        oxb *= w
        F += curl_T(oxb, h)                                   # curlᵀ(w Ω×B)
        del oxb

        w = self.w
        s = divergence(B, h)
        L2 = L2_WEIGHT * dV * float((w * s ** 2).sum(dtype=np.float64))
        s *= w * L2_WEIGHT
        for a in range(3):
            F[a] -= ddx_T(s, h, a)                            # - gradᵀ(w ∇·B)
        del s

        L3 = l3_term(B, F, self.Bobs, self.mask, self.nave, dV)
        return L1 + L2 + L3, (L1, L2, L3), F

    @staticmethod
    def step(B, B_prev, F, mue):
        B_prev[...] = B
        B[:, 1:-1, 1:-1, 1:-1] += mue * F[:, 1:-1, 1:-1, 1:-1]   # interior
        B[0:2, 1:-1, 1:-1, 0] += mue * F[0:2, 1:-1, 1:-1, 0]     # tangential components at z = 0

    @staticmethod
    def restore(B, B_prev):
        B[...] = B_prev


# --- Parallel implementation (Numba) -----------------------------------------
# Same formulae as NumpyBackend, but point by point in two passes over the
# grid, parallel over threads (prange over the x axis). Auxiliary arrays are
# allocated only once per level.
if HAVE_NUMBA:
    # Difference ddx along axes 0, 1, 2 at point (i, j, k); c = 1/(2h)
    @njit(inline='always', cache=True)
    def _d0(f, i, j, k, n, c):
        if 0 < i < n - 1:
            return c * (f[i + 1, j, k] - f[i - 1, j, k])
        if i == 0:
            return c * (-3.0 * f[0, j, k] + 4.0 * f[1, j, k] - f[2, j, k])
        return c * (3.0 * f[n - 1, j, k] - 4.0 * f[n - 2, j, k] + f[n - 3, j, k])

    @njit(inline='always', cache=True)
    def _d1(f, i, j, k, n, c):
        if 0 < j < n - 1:
            return c * (f[i, j + 1, k] - f[i, j - 1, k])
        if j == 0:
            return c * (-3.0 * f[i, 0, k] + 4.0 * f[i, 1, k] - f[i, 2, k])
        return c * (3.0 * f[i, n - 1, k] - 4.0 * f[i, n - 2, k] + f[i, n - 3, k])

    @njit(inline='always', cache=True)
    def _d2(f, i, j, k, n, c):
        if 0 < k < n - 1:
            return c * (f[i, j, k + 1] - f[i, j, k - 1])
        if k == 0:
            return c * (-3.0 * f[i, j, 0] + 4.0 * f[i, j, 1] - f[i, j, 2])
        return c * (3.0 * f[i, j, n - 1] - 4.0 * f[i, j, n - 2] + f[i, j, n - 3])

    # Transpose of ddx (ddx_T) at point m along the given axis, written as a "gather":
    # (D^T g)_m = sum_r D[r, m] g_r over the rows r that use point m.
    @njit(inline='always', cache=True)
    def _dT(g_m1, g_p1, g_0, g_n1, m, n, c):
        """g_m1 = g[m-1], g_p1 = g[m+1], g_0 = g[0], g_n1 = g[n-1]."""
        s = 0.0
        if 1 <= m - 1 <= n - 2:
            s += g_m1
        if 1 <= m + 1 <= n - 2:
            s -= g_p1
        if m == 0:
            s -= 3.0 * g_0
        elif m == 1:
            s += 4.0 * g_0
        elif m == 2:
            s -= g_0
        if m == n - 1:
            s += 3.0 * g_n1
        elif m == n - 2:
            s -= 4.0 * g_n1
        elif m == n - 3:
            s += g_n1
        return c * s

    @njit(inline='always', cache=True)
    def _dT0(g, i, j, k, n, c):
        return _dT(g[max(i - 1, 0), j, k], g[min(i + 1, n - 1), j, k],
                   g[0, j, k], g[n - 1, j, k], i, n, c)

    @njit(inline='always', cache=True)
    def _dT1(g, i, j, k, n, c):
        return _dT(g[i, max(j - 1, 0), k], g[i, min(j + 1, n - 1), k],
                   g[i, 0, k], g[i, n - 1, k], j, n, c)

    @njit(inline='always', cache=True)
    def _dT2(g, i, j, k, n, c):
        return _dT(g[i, j, max(k - 1, 0)], g[i, j, min(k + 1, n - 1)],
                   g[i, j, 0], g[i, j, n - 1], k, n, c)

    @njit(parallel=True, cache=True)
    def _kernel_forward(B, px, py, pz, pza, c, l2w, G, V, S):
        """First pass: J, div B, Omega; G = w_a(Omega^2 B - Omega x J), V = w_a Omega x B,
        S = l2w w div B, where w = px py pz (weight of L2) and w_a = px py pza (height-dependent
        weight of L1). Returns sum w_a|J x B|^2/B^2 and sum w (div B)^2 (without the factor h^3)."""
        nx, ny, nz = B.shape[1], B.shape[2], B.shape[3]
        Bx, By, Bz = B[0], B[1], B[2]
        # Sums over x planes are added only at the end in a fixed order: the result
        # does not depend on the number of threads or their scheduling (deterministic L).
        L1_part = np.zeros(nx)
        L2_part = np.zeros(nx)
        for i in prange(nx):
            L1 = 0.0
            L2 = 0.0
            for j in range(ny):
                for k in range(nz):
                    bx, by, bz = Bx[i, j, k], By[i, j, k], Bz[i, j, k]
                    jx = _d1(Bz, i, j, k, ny, c) - _d2(By, i, j, k, nz, c)
                    jy = _d2(Bx, i, j, k, nz, c) - _d0(Bz, i, j, k, nx, c)
                    jz = _d0(By, i, j, k, nx, c) - _d1(Bx, i, j, k, ny, c)
                    div = (_d0(Bx, i, j, k, nx, c) + _d1(By, i, j, k, ny, c)
                           + _d2(Bz, i, j, k, nz, c))
                    wxy = px[i] * py[j]
                    w = wxy * pz[k]
                    wa = wxy * pza[k]
                    b2 = bx * bx + by * by + bz * bz
                    ox = oy = oz = 0.0
                    if b2 > 0.0:
                        fx = jy * bz - jz * by                 # J×B
                        fy = jz * bx - jx * bz
                        fz = jx * by - jy * bx
                        L1 += wa * (fx * fx + fy * fy + fz * fz) / b2
                        ox, oy, oz = fx / b2, fy / b2, fz / b2
                    o2 = ox * ox + oy * oy + oz * oz
                    G[0, i, j, k] = wa * (o2 * bx - (oy * jz - oz * jy))
                    G[1, i, j, k] = wa * (o2 * by - (oz * jx - ox * jz))
                    G[2, i, j, k] = wa * (o2 * bz - (ox * jy - oy * jx))
                    V[0, i, j, k] = wa * (oy * bz - oz * by)
                    V[1, i, j, k] = wa * (oz * bx - ox * bz)
                    V[2, i, j, k] = wa * (ox * by - oy * bx)
                    S[i, j, k] = l2w * w * div
                    L2 += w * div * div
            L1_part[i] = L1
            L2_part[i] = L2
        return L1_part.sum(), L2_part.sum()

    @njit(parallel=True, cache=True)
    def _kernel_adjoint(V, S, c, F):
        """Second pass: F += curl^T(V) - grad^T(S) (on input F contains G)."""
        nx, ny, nz = S.shape
        Vx, Vy, Vz = V[0], V[1], V[2]
        for i in prange(nx):
            for j in range(ny):
                for k in range(nz):
                    F[0, i, j, k] += (_dT2(Vy, i, j, k, nz, c) - _dT1(Vz, i, j, k, ny, c)
                                      - _dT0(S, i, j, k, nx, c))
                    F[1, i, j, k] += (_dT0(Vz, i, j, k, nx, c) - _dT2(Vx, i, j, k, nz, c)
                                      - _dT1(S, i, j, k, ny, c))
                    F[2, i, j, k] += (_dT1(Vx, i, j, k, ny, c) - _dT0(Vy, i, j, k, nx, c)
                                      - _dT2(S, i, j, k, nz, c))

    @njit(parallel=True, cache=True)
    def _kernel_step(B, B_prev, F, mue):
        """B_prev = B; update of the free points: interior and tangential components at z = 0."""
        nx, ny, nz = B.shape[1], B.shape[2], B.shape[3]
        for i in prange(nx):
            for j in range(ny):
                for k in range(nz):
                    inner_xy = 0 < i < nx - 1 and 0 < j < ny - 1
                    for a in range(3):
                        B_prev[a, i, j, k] = B[a, i, j, k]
                        if inner_xy and (0 < k < nz - 1 or (k == 0 and a < 2)):
                            B[a, i, j, k] += mue * F[a, i, j, k]

    @njit(parallel=True, cache=True)
    def _kernel_copy(dst, src):
        for i in prange(dst.shape[1]):
            for a in range(3):
                dst[a, i] = src[a, i]


class NumbaBackend:
    """Parallel implementation (Numba), same formulae as NumpyBackend."""

    def __init__(self, shape, nd, h, Bobs, mask, nave, g1=None):
        self.px, self.py, self.pz = weight_profiles(shape, nd)
        self.pza = self.pz * (np.ones(shape[2]) if g1 is None else g1)
        self.h, self.Bobs, self.mask, self.nave = h, Bobs, mask, nave
        nx, ny, nz = shape
        self.F = np.empty((3, nx, ny, nz))     # G, after the second pass F
        self.V = np.empty((3, nx, ny, nz))
        self.S = np.empty((nx, ny, nz))
        self.name = f'numba ({numba.get_num_threads()} threads)'

    def evaluate(self, B):
        c = 1.0 / (2.0 * self.h)
        dV = self.h ** 3
        L1, L2 = _kernel_forward(B, self.px, self.py, self.pz, self.pza, c, L2_WEIGHT,
                                 self.F, self.V, self.S)
        _kernel_adjoint(self.V, self.S, c, self.F)
        L1, L2 = L1 * dV, L2 * dV * L2_WEIGHT
        L3 = l3_term(B, self.F, self.Bobs, self.mask, self.nave, dV)
        return L1 + L2 + L3, (L1, L2, L3), self.F

    @staticmethod
    def step(B, B_prev, F, mue):
        _kernel_step(B, B_prev, F, mue)

    @staticmethod
    def restore(B, B_prev):
        _kernel_copy(B, B_prev)


def make_backend(*args):
    if BACKEND == 'numba' and HAVE_NUMBA:
        return NumbaBackend(*args)
    return NumpyBackend(*args)


# ---------------------------------------------------------------------------
# Optimisation on one level
# ---------------------------------------------------------------------------
def optimize_level(B_init, Bobs, mask, nd, log, partial_prefix=None, state=None,
                   maxit=None, dz_m=None):
    """
    B_init (G): initial field; its side and top faces stay fixed.
    Bobs (G): magnetogram of the level. Returns (optimised field in G, info).

    partial_prefix: base name of the intermediate checkpoint files
                    (<prefix>_itNNNNNN.npz, every CHECKPOINT_EVERY_S seconds).
    state: state loaded from an intermediate checkpoint (resumed computation).
    """
    if maxit is None:                  # read at call time (config.ini may override MAXIT)
        maxit = MAXIT
    _, nx, ny, nz = B_init.shape
    nave = np.sqrt((nx - 2 * nd - 1) * (ny - 2 * nd - 1))
    h = 1.0 / nave

    if state is None:
        B = B_init.astype(np.float64)
        B[:, :, :, 0] = Bobs                       # magnetogram into the bottom layer
        Bave = float(np.sqrt((B[:, nd:nx - nd, nd:ny - nd, 0] ** 2).sum(axis=0)).mean())
        B /= Bave
        mue = 0.1 * h * h
        it, rejected, statcount, L_old, L_diag = 0, 0, 0, None, None
    else:                                          # resume from a checkpoint
        B = np.array(state['B_norm'], dtype=np.float64)    # normalised field
        Bave = float(state['Bave'])
        mue = float(state['mue'])
        it, rejected, statcount = int(state['it']), int(state['rejected']), int(state['statcount'])
        L_old = None          # the first evaluation after a restart is always accepted
        L_diag = float(state['L_diag']) if np.isfinite(state['L_diag']) else None
        log(f"    resuming at iteration {it} (mue/h^2 = {mue / h ** 2:.4f})")
    g1 = l1_height_profile(nz, dz_m)
    backend = make_backend((nx, ny, nz), nd, h, Bobs / Bave, mask, nave, g1)
    log(f"    kernel: {backend.name}")
    if L1_LAYER_MM > 0:
        log(f"    weight of L1: transition layer {L1_LAYER_MM} Mm ({layer_top_index(nz, dz_m)} layers), "
            f"g(z) = {', '.join(f'{v:.2f}' for v in g1[:min(6, nz)])}, ...")

    B_prev = np.empty_like(B)
    t0 = t_ckpt = time.time()
    L1 = L2 = L3 = np.nan
    restored = False
    while it < maxit and statcount < 10 and mue > 1e-7 * h * h:
        L, (L1, L2, L3), F = backend.evaluate(B)
        # After a rejection the restored, previously accepted state is evaluated and is
        # always accepted. Otherwise round-off noise in L could
        # "reject" it again and the step would shrink without any progress.
        if not restored and L_old is not None and L > L_old:   # step rejected
            backend.restore(B, B_prev)
            mue /= 2.0
            rejected += 1
            restored = True
            continue
        restored = False
        mue *= 1.01
        L_old = L

        # state before the diagnostics of this iteration: reproduced exactly on resume
        if partial_prefix and time.time() - t_ckpt > CHECKPOINT_EVERY_S:
            fname = f'{partial_prefix}_it{it:06d}.npz'
            save_npz(fname, B_norm=B, Bave=Bave, mue=mue / 1.01, it=it, rejected=rejected,
                     statcount=statcount, L_diag=L_diag if L_diag is not None else np.nan)
            prune_partials(partial_prefix)
            log(f"    intermediate checkpoint: {fname}")
            t_ckpt = time.time()

        if it % DIAG_STEP == 0:
            gradL = abs((L - L_diag) / L) if L_diag is not None else 1.0
            statcount = statcount + 1 if gradL < 1e-4 else 0
            L_diag = L
            if it % (10 * DIAG_STEP) == 0:
                log(f"    {it:6d}  L = {L:.5e}  L1 = {L1:.4e}  L2 = {L2:.4e}  L3 = {L3:.3e}  "
                    f"mue/h² = {mue / h ** 2:.3f}  gradL/L = {gradL:.1e}  ({time.time() - t0:.0f} s)")

        backend.step(B, B_prev, F, mue)
        it += 1

    reason = ('maxit' if it >= maxit else 'stationary' if statcount >= 10 else 'small step')
    log(f"    finished: {it} iterations, {rejected} rejected steps, reason: {reason}, "
        f"L = {L_old:.5e} (L1 {L1:.3e}, L2 {L2:.3e}, L3 {L3:.3e}), {time.time() - t0:.0f} s")
    info = dict(L=L_old, L1=L1, L2=L2, L3=L3, iterations=it, rejected=rejected, reason=reason)
    return B * Bave, info


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def _face(axis, side):
    idx = [slice(None)] * 3
    idx[axis] = side
    return tuple(idx)


def _face_weights(shape, axis):
    """Trapezoidal weights of the face perpendicular to axis `axis` (for flux computation)."""
    o = [b for b in range(3) if b != axis]
    w = [np.r_[0.5, np.ones(shape[b] - 2), 0.5] for b in o]
    return np.outer(w[0], w[1])


def closed_surface_flux(B):
    """Net outward flux through the six faces (trapezoidal), relative to sum |B.n| dS."""
    total = total_abs = 0.0
    for a in range(3):
        ww = _face_weights(B.shape[1:], a)
        lo, hi = B[a][_face(a, 0)], B[a][_face(a, -1)]
        total += float((ww * (hi - lo)).sum())
        total_abs += float((ww * (np.abs(hi) + np.abs(lo))).sum())
    return total / total_abs


def balance_side_flux(B):
    """Uniformly correct the normal component at the sides and top so that the net flux
    through the closed boundary vanishes (the bottom = magnetogram is kept). Returns the
    correction relative to sum |B.n| dS."""
    total = area = total_abs = 0.0
    for a in range(3):
        ww = _face_weights(B.shape[1:], a)
        lo, hi = B[a][_face(a, 0)], B[a][_face(a, -1)]
        total += float((ww * (hi - lo)).sum())
        total_abs += float((ww * (np.abs(hi) + np.abs(lo))).sum())
        area += (1.0 if a == 2 else 2.0) * float(ww.sum())
    c = total / area
    for a in range(3):
        B[a][_face(a, -1)] -= c
        if a != 2:
            B[a][_face(a, 0)] += c
    return total / total_abs


def trapezoid_weights(n, lo, hi):
    w = np.zeros(n)
    w[lo:hi] = 1.0
    w[lo] = w[hi - 1] = 0.5
    return w


def integrate(f, weights):
    """sum f * w_x w_y w_z (trapezoidal), without large temporary arrays."""
    wx, wy, wz = weights
    return float(((f.astype(np.float64) @ wz) @ wy) @ wx)


B_BINS = ((0.0, 100.0, '0–100 G'), (100.0, 500.0, '100–500 G'), (500.0, np.inf, '>500 G'))


def quality_metrics(B, nd, trim_bottom, Bp=None, only_div=False):
    """
    Metrics in the inner region x, y in [nd, n-nd), z in [trim_bottom, nz-nd),
    in total and separately for points with |B| in the ranges B_BINS:
      sigma_J    = sqrt(int |J x B|^2/B^2 / int |J|^2)   (rms sin(theta), J^2-weighted)
      sigma_J_CW = Σ|J| sin θ / Σ|J|                  (deRosa et al.)
      f_div      = (1/6) sqrt(int (div B)^2 / int B^2)    (unit step, independent of dx)
      V, E       = fraction of the volume and energy of the region falling into the range
      cross      = 2 int B_p.(B-B_p) in the range / int B^2 of the region (if B_p is given)
    The field is cropped to the region + 1 point (interior derivatives are unchanged).
    Returns a dict {'total': {...}, '0–100 G': {...}, ...}.
    """
    _, nx, ny, nz = B.shape
    z_lo = max(trim_bottom - 1, 0)
    crop = (slice(None), slice(nd - 1, nx - nd + 1), slice(nd - 1, ny - nd + 1),
            slice(z_lo, nz - nd + 1))
    Bc = B[crop]
    z0 = trim_bottom - z_lo
    region = (slice(1, Bc.shape[1] - 1), slice(1, Bc.shape[2] - 1), slice(z0, Bc.shape[3] - 1))
    wts = [trapezoid_weights(Bc.shape[1], 1, Bc.shape[1] - 1),
           trapezoid_weights(Bc.shape[2], 1, Bc.shape[2] - 1),
           trapezoid_weights(Bc.shape[3], z0, Bc.shape[3] - 1)]

    B2 = (Bc ** 2).sum(axis=0)
    absB = np.sqrt(B2)
    bins = [('total', None)] + [(name, (absB >= lo) & (absB < hi)) for lo, hi, name in B_BINS]
    del absB
    res = {name: {} for name, _ in bins}

    def integ(f, m):
        return integrate(f if m is None else f * m, wts)

    B2_tot = integ(B2, None)
    ones = np.ones(B2.shape, dtype=np.float32)
    V_tot = integ(ones, None)
    for name, m in bins:
        res[name]['V'] = (integ(ones, m) if m is not None else V_tot) / V_tot
        res[name]['E'] = integ(B2, m) / B2_tot
        res[name]['cross'] = np.nan
    del ones

    div2 = divergence(Bc, 1.0) ** 2
    for name, m in bins:
        b2 = integ(B2, m)
        res[name]['f_div'] = np.sqrt(integ(div2, m) / b2) / 6.0 if b2 > 0 else np.nan
    del div2
    if only_div:
        return res

    J = curl(Bc, 1.0)
    J2 = (J ** 2).sum(axis=0)
    jperp2 = (cross(J, Bc) ** 2).sum(axis=0) / np.where(B2 > 0, B2, 1.0)
    del J
    absJ_r, jperp_r = np.sqrt(J2[region]), np.sqrt(jperp2[region])
    for name, m in bins:
        j2 = integ(J2, m)
        res[name]['sigma_J'] = np.sqrt(integ(jperp2, m) / j2) if j2 > 0 else np.nan
        mr = Ellipsis if m is None else m[region]
        sj = absJ_r[mr].sum(dtype=np.float64)
        res[name]['sigma_J_CW'] = jperp_r[mr].sum(dtype=np.float64) / sj if sj > 0 else np.nan
    del J2, jperp2, absJ_r, jperp_r

    if Bp is not None:
        Bpc = Bp[crop]
        cross_density = np.zeros(B2.shape)
        for a in range(3):
            cross_density += 2.0 * Bpc[a] * (Bc[a] - Bpc[a])
        for name, m in bins:
            res[name]['cross'] = integ(cross_density, m) / B2_tot
    return res


def energies(B, Bp, nd, dx_m, z_split=0):
    """E = int B^2/(2 mu0) dV, E_pot, E_J = int (B-B_p)^2/(2 mu0) dV and the cross term 2 int B_p.B_J,
    in J, for the full box and the inner region (x, y in [nd, n-nd), z in [0, nz-nd)); if
    z_split > 0, also separately for the inner region below and above layer z_split."""
    _, nx, ny, nz = B.shape
    to_joule = GAUSS ** 2 / (2 * MU0) * dx_m ** 3
    wx, wy = trapezoid_weights(nx, nd, nx - nd), trapezoid_weights(ny, nd, ny - nd)
    regions = {
        'full box': [trapezoid_weights(nx, 0, nx), trapezoid_weights(ny, 0, ny),
                     trapezoid_weights(nz, 0, nz)],
        'inner region': [wx, wy, trapezoid_weights(nz, 0, nz - nd)],
    }
    if 0 < z_split < nz - nd - 1:
        regions['  in layer'] = [wx, wy, trapezoid_weights(nz, 0, z_split + 1)]
        regions['  above layer'] = [wx, wy, trapezoid_weights(nz, z_split, nz - nd)]
    result = {}
    for name, wts in regions.items():
        E = Ep = EJ = cross_term = 0.0
        for a in range(3):
            bj = B[a] - Bp[a]
            E += integrate(B[a] ** 2, wts)
            Ep += integrate(Bp[a] ** 2, wts)
            EJ += integrate(bj ** 2, wts)
            cross_term += 2.0 * integrate(Bp[a] * bj, wts)
        result[name] = (E * to_joule, Ep * to_joule, EJ * to_joule, cross_term * to_joule)
    return result


def functional_parts(B, Bobs, mask, nd, Bave, dz_m=None):
    """(L1, L2, L3) of field B in the normalisation of the level (same Bave to compare fields)."""
    _, nx, ny, nz = B.shape
    nave = np.sqrt((nx - 2 * nd - 1) * (ny - 2 * nd - 1))
    backend = make_backend((nx, ny, nz), nd, 1.0 / nave, Bobs / Bave, mask, nave,
                           l1_height_profile(nz, dz_m))
    return backend.evaluate(B / Bave)[1]


def bottom_diagnostics(B, Bref, nd):
    """
    Compare the bottom layer of B with the magnetogram Bref (both in G) in the inner
    region x, y in [nd, n-nd), in total and by |Bref| in the ranges B_BINS:
      N        fraction of points
      Bt_rms   rms |B_t| of the magnetogram (for comparison)
      dBt_rms  rms |dB_t| = |B_t - B_t,ref|, also the 99th percentile and the maximum
      rel      dBt_rms / Bt_rms
      dphi     mean |azimuth change| of the tangential field weighted by |B_t,ref| (degrees)
      dBz_max  max |dBz| (at round-off level for fixed Bz)
    """
    _, nx, ny, _ = B.shape
    xy = (slice(nd, nx - nd), slice(nd, ny - nd))
    bt = B[0:2, :, :, 0][(slice(None),) + xy]
    bt_ref = Bref[0:2][(slice(None),) + xy]
    absB_ref = np.sqrt((Bref[:, xy[0], xy[1]] ** 2).sum(axis=0))
    dbt = np.sqrt(((bt - bt_ref) ** 2).sum(axis=0))
    bt_ref_abs = np.sqrt((bt_ref ** 2).sum(axis=0))
    cross_z = bt_ref[0] * bt[1] - bt_ref[1] * bt[0]
    dot = (bt_ref * bt).sum(axis=0)
    dphi = np.degrees(np.abs(np.arctan2(cross_z, dot)))
    res = {'dBz_max': float(np.abs(B[2, xy[0], xy[1], 0] - Bref[2][xy]).max())}
    bins = [('total', np.ones(absB_ref.shape, dtype=bool))] + \
           [(name, (absB_ref >= lo) & (absB_ref < hi)) for lo, hi, name in B_BINS]
    for name, m in bins:
        if not m.any():
            res[name] = dict(N=0.0, Bt_rms=np.nan, dBt_rms=np.nan, dBt_p99=np.nan,
                             dBt_max=np.nan, rel=np.nan, dphi=np.nan)
            continue
        bt_rms = float(np.sqrt((bt_ref_abs[m] ** 2).mean()))
        d_rms = float(np.sqrt((dbt[m] ** 2).mean()))
        wsum = float(bt_ref_abs[m].sum())
        res[name] = dict(N=float(m.mean()), Bt_rms=bt_rms, dBt_rms=d_rms,
                         dBt_p99=float(np.percentile(dbt[m], 99)), dBt_max=float(dbt[m].max()),
                         rel=d_rms / bt_rms if bt_rms > 0 else np.nan,
                         dphi=float((dphi[m] * bt_ref_abs[m]).sum() / wsum) if wsum > 0 else np.nan)
    return res


def level_diagnostics(B, nd, dx_m, trim_bottom, Bp=None, Bobs=None, Bobs_raw=None, layer_top=0):
    """Potential field, metrics (in total and by |B|), energies of one level and comparison
    of the bottom with the cleaned (Bobs) and the original (Bobs_raw) magnetogram.
    Bp can be passed if the normal boundary component has not changed (projection)."""
    if Bp is None:
        Bp, flux_imb = neumann_potential_field(B, keep_bottom=True)
    else:
        flux_imb = closed_surface_flux(B)
    q = quality_metrics(B, nd, trim_bottom, Bp=Bp)
    q_pot = quality_metrics(Bp, nd, trim_bottom, only_div=True)
    d = dict(q=q, f_div_pot=q_pot['total']['f_div'],
             En=energies(B, Bp, nd, dx_m, z_split=layer_top),
             flux=closed_surface_flux(B), flux_imb=flux_imb, nd=nd, dx_m=dx_m,
             trim_bottom=trim_bottom, shape=B.shape[1:])
    if layer_top > trim_bottom:
        d['q_above'] = quality_metrics(B, nd, layer_top, Bp=Bp)
        d['layer_top'] = layer_top
    if Bobs is not None:
        d['bottom'] = bottom_diagnostics(B, Bobs, nd)
    if Bobs_raw is not None:
        d['bottom_raw'] = bottom_diagnostics(B, Bobs_raw, nd)
    return Bp, d


def log_bottom(log, r, title):
    log(f"    {title}:")
    log(f"      {'|B| range':>11s} {'points':>7s} {'|B_t| rms':>10s} {'|ΔB_t| rms':>11s} "
        f"{'99 %':>8s} {'max':>8s} {'relative':>10s} {'d azimuth':>9s}")
    for name in [n for _, _, n in B_BINS] + ['total']:
        x = r[name]
        log(f"      {name:>11s} {x['N']:7.3f} {x['Bt_rms']:8.1f} G {x['dBt_rms']:9.1f} G "
            f"{x['dBt_p99']:6.1f} G {x['dBt_max']:6.1f} G {x['rel']:10.3f} {x['dphi']:7.2f}°")
    log(f"      (azimuth change weighted by |B_t|; max |dBz| = {r['dBz_max']:.2e} G)")


def log_quality_table(log, q):
    log(f"      {'|B| range':>11s} {'volume':>7s} {'energy':>8s} {'sigma_J':>8s} "
        f"{'sigma_J_CW':>10s} {'angle':>7s} {'f_div':>10s} {'cross/E':>10s}")
    for name in [n for _, _, n in B_BINS] + ['total']:
        r = q[name]
        ang = np.degrees(np.arcsin(min(r['sigma_J_CW'], 1.0))) if np.isfinite(r['sigma_J_CW']) else np.nan
        log(f"      {name:>11s} {r['V']:7.3f} {r['E']:8.3f} {r['sigma_J']:8.4f} "
            f"{r['sigma_J_CW']:10.4f} {ang:6.2f}° {r['f_div']:10.3e} {r['cross']:+10.3e}")


def log_diagnostics(log, d, title):
    nx, ny, nz = d['shape']
    nd, tb, q = d['nd'], d['trim_bottom'], d['q']
    c = q['total']
    log(f"    --- {title}: {nx}×{ny}×{nz}, dx = dy = dz = {d['dx_m'] / 1e3:.3f} km ---")
    log(f"    Metrics in the inner region x, y in [{nd}, n-{nd}), z in [{tb}, nz-{nd}):")
    log(f"      sigma_J = {c['sigma_J']:.5f}   sigma_J_CW = {c['sigma_J_CW']:.5f} "
        f"(angle {np.degrees(np.arcsin(min(c['sigma_J_CW'], 1.0))):.2f} deg)   "
        f"f_div = {c['f_div']:.4e}   f_div(B_pot) = {d['f_div_pot']:.4e}")
    log(f"      flux through the closed boundary = {d['flux']:+.3e}")
    log_quality_table(log, q)
    log(f"      (volume, energy and the cross term 2 int B_p.B_J dV as fractions of the metric region, "
        f"i.e. without the {tb} bottom layers; energies below are from z = 0)")
    if 'q_above' in d:
        lt = d['layer_top']
        c2 = d['q_above']['total']
        log(f"    Metrics above the transition layer, z in [{lt}, nz-{nd}) "
            f"(z ≥ {lt * d['dx_m'] / 1e6:.2f} Mm):")
        log(f"      sigma_J = {c2['sigma_J']:.5f}   sigma_J_CW = {c2['sigma_J_CW']:.5f} "
            f"(angle {np.degrees(np.arcsin(min(c2['sigma_J_CW'], 1.0))):.2f} deg)   "
            f"f_div = {c2['f_div']:.4e}")
        log_quality_table(log, d['q_above'])
    log("    Energies [J] (E = ∫B²/(2μ0) dV, B_J = B - B_pot):")
    for name, (E, Ep, EJ, cr) in d['En'].items():
        log(f"      {name:15s} E = {E:.4e}  E_pot = {Ep:.4e}  E_J = {EJ:.4e}  "
            f"E - E_pot = {E - Ep:+.4e}  E/E_pot = {E / Ep:.4f}  cross = {cr / E:+.3e} E")
    if any(k.startswith('  ') for k in d['En']):
        log("      (in layer / above layer: B_J has a non-zero normal component on the dividing plane,\n"
            "       so the cross term need not vanish even for a solenoidal field)")
    if 'bottom' in d:
        log_bottom(log, d['bottom'], "Bottom vs. cleaned magnetogram (input of the optimisation)")
    if 'bottom_raw' in d:
        log_bottom(log, d['bottom_raw'], "Bottom vs. original magnetogram B0.fits "
                   "(including flux balancing and preprocessing)")


def log_level_summary(log, diags):
    log("Evolution over levels (inner region; 'p' = after projection onto a solenoidal field):")
    log(f"  {'level':>6s} {'grid':>14s} {'L1':>10s} {'L2':>10s} {'sigma_J':>8s} "
        f"{'sigma_J_CW':>10s} {'f_div':>10s} {'E/E_pot':>8s} {'cross/E':>10s}")
    for label, d in diags.items():
        c = d['q']['total']
        E, Ep, EJ, cr = d['En']['inner region']
        L1, L2 = d.get('L1', np.nan), d.get('L2', np.nan)
        above = (f"  above layer sigma_J_CW {d['q_above']['total']['sigma_J_CW']:.4f}"
                 if 'q_above' in d else '')
        log(f"  {label:>6s} {'×'.join(map(str, d['shape'])):>14s} {L1:10.4e} {L2:10.4e} "
            f"{c['sigma_J']:8.4f} {c['sigma_J_CW']:10.4f} {c['f_div']:10.3e} {E / Ep:8.4f} "
            f"{cr / E:+10.3e}{above}")
    log(f"  (L1, L2 in the normalisation of each level; L2 including the weight L2_WEIGHT = {L2_WEIGHT})")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_cube(filename, B, dx_m, extra):
    """
    Format of plot_3D_field.py: array (3, Y, X, Z), components (By, Bx, Bz), sign -B.
    Internally B is [component (Bx, By, Bz), ix, iy, iz].
    """
    native = np.empty((3, B.shape[2], B.shape[1], B.shape[3]), dtype=OUTPUT_DTYPE)
    for k, comp in enumerate((1, 0, 2)):                     # (By, Bx, Bz)
        native[k] = -np.transpose(B[comp], (1, 0, 2))        # [ix, iy, iz] -> [iy, ix, iz]
    hdr = fits.Header()
    hdr['BUNIT'] = ('G', 'stored as -B, components (By, Bx, Bz)')
    hdr['AXES'] = ('COMP,Y,X,Z', 'numpy axis order (plot_3D_field.py)')
    hdr['DX_MM'] = (dx_m / 1e6, 'grid step [Mm], dx = dy = dz')
    hdr['NLFFFND'] = (ND, 'boundary layer nd')
    for k, v in extra.items():
        hdr[k] = v
    fits.PrimaryHDU(native, header=hdr).writeto(filename, overwrite=True)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
# Each run has its own directory  <CHECKPOINT_DIR>/run_YYYYMMDD_HHMMSS/  with:
#   magnetogram_clean.npz                 cleaned (and padded) magnetogram (input of all levels)
#   level{k}of{N}_{nx}x{ny}x{nz}.npz      result of level k (B in G, [Bx,By,Bz], ix, iy, iz)
#   level{k}of{N}_{nx}x{ny}x{nz}.fits     the same in the format of plot_3D_field.py (cropped)
#   level{k}of{N}_{nx}x{ny}x{nz}_it{NNNNNN}.npz   intermediate state within a level
#                                         (normalised B_norm = B/Bave, step, counters)
# File names contain the level, size and iteration number, so nothing is overwritten.
LEVEL_RE = re.compile(r'level(\d+)of(\d+)_(\d+)x(\d+)x(\d+)(?:_it(\d+))?\.npz$')


def save_npz(fname, **arrays):
    """Atomic write: first a temporary file, then renaming (an interruption during
    writing does not leave a corrupted checkpoint)."""
    tmp = fname[:-4] + '.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, fname)


def prune_partials(prefix):
    """Keep only the KEEP_PARTIALS newest intermediate checkpoints of a level."""
    if KEEP_PARTIALS <= 0:
        return
    d, base = os.path.split(prefix)
    files = sorted(f for f in os.listdir(d) if f.startswith(base + '_it') and f.endswith('.npz')
                   and not f.endswith('.tmp.npz'))
    for f in files[:-KEEP_PARTIALS]:
        os.remove(os.path.join(d, f))


def level_name(k, shape):
    nx, ny, nz = shape
    return f'level{k}of{N_LEVELS}_{nx}x{ny}x{nz}'


def find_resume_point(run_dir):
    """Return (last completed level, its file, newest intermediate file of the
    following level or None)."""
    done, partials = {}, {}
    for f in os.listdir(run_dir):
        m = LEVEL_RE.match(f)
        if not m or int(m.group(2)) != N_LEVELS:
            continue
        k = int(m.group(1))
        if m.group(6) is None:
            done[k] = os.path.join(run_dir, f)
        else:
            partials.setdefault(k, []).append((int(m.group(6)), os.path.join(run_dir, f)))
    last = max(done) if done else 0
    nxt = sorted(partials.get(last + 1, []))
    return last, done.get(last), (nxt[-1][1] if nxt else None)


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------
def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else CONFIG_FILE
    unknown = load_config(config_path)
    resume = RESUME_RUN is not None
    log = Log(LOG_FILE, append=resume)
    t_start = time.time()
    if HAVE_NUMBA:
        numba.set_num_threads(min(N_THREADS, numba.config.NUMBA_NUM_THREADS))
    log(f"NLFFF extrapolation, {time.strftime('%Y-%m-%d %H:%M:%S')}, configuration {config_path}"
        + (f"  -- RESUMING run {RESUME_RUN}" if resume else ''))
    log(f"NZ = {NZ}, ND = {ND}, multigrid levels = {N_LEVELS}, MAXIT = {MAXIT}, "
        f"L2_WEIGHT = {L2_WEIGHT}, L3_WEIGHT = {L3_WEIGHT}, MASK = {MASK_MODE}, "
        f"PROJECTION = {PROJECTION}, STOP_AFTER_LEVEL = {STOP_AFTER_LEVEL}")
    log(f"PAD = {PAD}, FLUX_BALANCE = {FLUX_BALANCE}, PREPROCESS = {PREPROCESS}, "
        f"L1_LAYER_MM = {L1_LAYER_MM}, L1_LAYER_BOTTOM = {L1_LAYER_BOTTOM}, "
        f"DIAG_ND = {DIAG_ND}, TRIM_BOTTOM = {TRIM_BOTTOM}")
    if unknown:
        log(f"WARNING: unknown entries in {config_path}: {', '.join(unknown)}")
    if PROJECTION not in PROJECTION_MODES:
        raise ValueError(f"[projection] mode = {PROJECTION}: allowed values {PROJECTION_MODES}")
    if BACKEND == 'numba' and not HAVE_NUMBA:
        log("WARNING: numba is not available, computing single-threaded with NumPy")

    # --- magnetogram: cleaning and padding -------------------------------------------
    extra = {}
    if resume:
        run_dir = RESUME_RUN
        dm = np.load(os.path.join(run_dir, 'magnetogram_clean.npz'))
        Bm, Bpad, data_mask, pad = dm['Bm'], dm['Bpad'], dm['mask'], int(dm['pad'])
        if np.isfinite(dm['eps']):
            extra['FLUXEPS'] = (float(dm['eps']), 'relative net Bz flux removed (scaling)')
        log(f"Magnetogram (cleaned and padded) loaded from {run_dir}, padding {pad} points")
        Bm_raw = read_magnetogram(INPUT_FILE, log) if os.path.exists(INPUT_FILE) else None
    else:
        run_dir = os.path.join(CHECKPOINT_DIR, time.strftime('run_%Y%m%d_%H%M%S'))
        os.makedirs(run_dir, exist_ok=False)
        Bm = read_magnetogram(INPUT_FILE, log)
        Bm_raw = Bm.copy()
        eps = np.nan
        if FLUX_BALANCE:
            Bm, eps = balance_flux(Bm)
            log(f"  flux balancing by rescaling: net Bz flux was {eps:+.4e} sum|Bz|")
            extra['FLUXEPS'] = (eps, 'relative net Bz flux removed (scaling)')
        if PREPROCESS:
            Bm = preprocess(Bm, log)
        pad = PAD
        if pad > 0:
            Bpad, data_mask, pinfo = pad_magnetogram(Bm, pad)
            log(f"  magnetogram padded by {pad} points on each side: "
                f"{Bm.shape[1]}×{Bm.shape[2]} -> {Bpad.shape[1]}×{Bpad.shape[2]}")
            log(f"    net Bz flux of the data {pinfo['eps_data']:+.4e} sum|Bz| balanced by a ring "
                f"with amplitude {pinfo['ring_G']:+.2f} G; max |B| in the padding "
                f"{pinfo['max_pad_G']:.1f} G; residual flux {pinfo['net_after']:+.1e}")
            extra['PADEPS'] = (pinfo['eps_data'], 'net Bz flux of data, balanced in padding')
        else:
            Bpad, data_mask = Bm, np.ones(Bm.shape[1:])
        save_npz(os.path.join(run_dir, 'magnetogram_clean.npz'), Bm=Bm, Bpad=Bpad,
                 mask=data_mask, pad=pad, eps=eps)
        log(f"Checkpoints are saved in {run_dir}")

    f = 2 ** (N_LEVELS - 1)
    NX, NY = Bpad.shape[1:]
    if NX % f or NY % f or NZ % f or pad % f:
        raise ValueError(f"Dimensions {NX}x{NY}x{NZ} (with padding) and the padding {pad} "
                         f"must be divisible by {f}.")
    nx_full = Bm.shape[1]
    dx_m = (X_TARGET.max() - X_TARGET.min()) / (nx_full - 1) * L0_M
    log(f"Grid step dx = dy = dz = {dx_m / 1e3:.3f} km; computational box {NX}x{NY}x{NZ}, "
        f"output cropped to {Bm.shape[1]}x{Bm.shape[2]}x{NZ}")

    # --- where to resume --------------------------------------------------------
    level_done, B, partial = 0, None, None
    projected_loaded = False           # B is already projected (resuming in 'apply'/'final')
    if resume:
        level_done, done_file, partial_file = find_resume_point(run_dir)
        if done_file:
            proj_file = done_file[:-4] + '_proj.npz'
            if os.path.exists(proj_file) and (PROJECTION == 'apply' or
                                              (PROJECTION == 'final' and level_done == N_LEVELS)):
                done_file = proj_file
                projected_loaded = True
            B = np.load(done_file)['B']
            log(f"Completed levels 1..{level_done}, loaded {done_file}")
        if partial_file:
            partial = dict(np.load(partial_file))
            log(f"Intermediate state of level {level_done + 1}: {partial_file}")

    # --- magnetograms and masks of all levels -------------------------------------------
    mags_pad, masks, mags, mags_raw = [Bpad], [data_mask], [Bm], [Bm_raw]
    for _ in range(N_LEVELS - 1):
        mags_pad.append(downsample_magnetogram(mags_pad[-1]))
        masks.append(downsample_2d(masks[-1]))
        mags.append(downsample_magnetogram(mags[-1]))
        mags_raw.append(downsample_magnetogram(mags_raw[-1]) if Bm_raw is not None else None)
    mags_pad, masks, mags, mags_raw = mags_pad[::-1], masks[::-1], mags[::-1], mags_raw[::-1]

    diags = {}                         # label ('1', '1p', ...) -> diagnostics
    Bp_final = None
    for k, Bobs in enumerate(mags_pad, start=1):
        if k <= level_done:
            continue
        scale = 2 ** (N_LEVELS - k)
        nz, nd, pk = NZ // scale, ND // scale, pad // scale
        nd_diag = max(1, DIAG_ND // scale)
        dxk = dx_m * scale
        mask_k = make_mask(Bobs, masks[k - 1])
        shape = Bobs.shape[1:] + (nz,)
        log(f"Level {k}/{N_LEVELS}: {shape[0]}x{shape[1]}x{nz} (data {shape[0] - 2 * pk}x"
            f"{shape[1] - 2 * pk}, padding {pk}), nd = {nd}")
        if partial is None:
            if B is None:
                # the Green's-function field gives the side and top faces (relax4 23 0); the Neumann
                # problem turns it into a potential field with Bz at z = 0 equal to the magnetogram
                B = green_potential_field(Bobs[2], nz)
                B[2, :, :, 0] = Bobs[2]
                B, imb = neumann_potential_field(B, keep_bottom=True)
                log(f"    initial potential field: Green's function + Neumann problem "
                    f"(flux correction of sides and top {imb:+.2e})")
            else:
                B = upsample_cube(B)                       # rebin3d
            B[:, :, :, 0] = Bobs                           # magnetogram into the bottom layer
            imb = balance_side_flux(B)                     # zero flux through the closed boundary
            log(f"    correction of the normal component at sides and top: {imb:+.2e} sum|B.n|, "
                f"flux through the closed boundary now {closed_surface_flux(B):+.1e}")
        else:
            B = partial['B_norm']                          # only for the grid shape

        prefix = os.path.join(run_dir, level_name(k, shape))
        B, info = optimize_level(B, Bobs, mask_k, nd, log,
                                 partial_prefix=prefix, state=partial, dz_m=dxk)
        partial = None
        save_npz(prefix + '.npz', B=B, nd=nd, pad=pk, nd_diag=nd_diag, **info)
        write_cube(prefix + '.fits', crop_cube(B, pk), dxk,
                   {'LEVEL': (k, 'multigrid level'), 'NDLEVEL': (nd, 'boundary layer at this level')})
        log(f"    saved: {prefix}.npz (full box), {prefix}.fits (cropped)")

        # level diagnostics on the cropped cube (data area), margin nd_diag from the data edge
        t_d = time.time()
        trim = max(1, int(round(TRIM_BOTTOM / scale)))
        Bave = float(np.sqrt((B[:, nd:-nd, nd:-nd, 0] ** 2).sum(axis=0)).mean())
        ltop = layer_top_index(nz, dxk)
        Bc = crop_cube(B, pk)
        Bp, d = level_diagnostics(Bc, nd_diag, dxk, trim, Bobs=mags[k - 1],
                                  Bobs_raw=mags_raw[k - 1], layer_top=ltop)
        d['L1'], d['L2'], _ = functional_parts(B, Bobs, mask_k, nd, Bave, dz_m=dxk)
        diags[str(k)] = d
        Bp_final = Bp
        log_diagnostics(log, d, f"Diagnostics of level {k}/{N_LEVELS} (cropped cube)")
        log(f"    (diagnostics {time.time() - t_d:.0f} s)")

        if PROJECTION in ('diagnose', 'apply') or (PROJECTION == 'final' and k == N_LEVELS):
            t_d = time.time()
            Bs = solenoidal_projection(B)                  # full (padded) box
            save_npz(prefix + '_proj.npz', B=Bs, nd=nd, pad=pk, nd_diag=nd_diag)
            Bsc = crop_cube(Bs, pk)
            write_cube(prefix + '_proj.fits', Bsc, dxk,
                       {'LEVEL': (k, 'multigrid level'), 'PROJECT': (True, 'solenoidal projection')})
            # cropping changes the normal component on the cut planes -> own potential field
            Bps, ds = level_diagnostics(Bsc, nd_diag, dxk, trim, Bobs=mags[k - 1], layer_top=ltop)
            ds['L1'], ds['L2'], _ = functional_parts(Bs, Bobs, mask_k, nd, Bave, dz_m=dxk)
            diags[f'{k}p'] = ds
            dBt = np.sqrt(((Bsc[0:2, :, :, 0] - Bc[0:2, :, :, 0]) ** 2).sum(axis=0))
            E_raw, E_s = d['En']['inner region'][0], ds['En']['inner region'][0]
            log(f"    Projection onto a solenoidal field (saved {prefix}_proj.npz/.fits):")
            log(f"      L1 {d['L1']:.4e} -> {ds['L1']:.4e},  L2 {d['L2']:.4e} -> {ds['L2']:.4e},  "
                f"E(inner) x {E_s / E_raw:.4f}")
            log(f"      change of the tangential field at z = 0 (data): mean {dBt.mean():.2f} G, "
                f"99 % below {np.percentile(dBt, 99):.2f} G, max {dBt.max():.2f} G")
            log_diagnostics(log, ds, f"Diagnostics of level {k}/{N_LEVELS} after projection (cropped cube)")
            log(f"    (projection and diagnostics {time.time() - t_d:.0f} s)")
            if PROJECTION in ('apply', 'final'):
                B, Bp_final = Bs, Bps
                projected_loaded = True
            del Bs, Bsc

        if STOP_AFTER_LEVEL is not None and k >= STOP_AFTER_LEVEL:
            log("")
            log(f"Stopped after level {k} (STOP_AFTER_LEVEL). Output files {OUTPUT_FILE} and "
                f"{POTENTIAL_FILE} are not written; the level fields are in {run_dir}.")
            log_level_summary(log, diags)
            log(f"Total time {time.time() - t_start:.0f} s")
            log.close()
            return

    # --- outputs (cropped to the original size) ------------------------------------------
    final = f'{N_LEVELS}p' if PROJECTION in ('apply', 'final') else str(N_LEVELS)
    if PROJECTION == 'final' and not projected_loaded:
        # resuming after all levels were completed, projection not yet done
        t_d = time.time()
        B = solenoidal_projection(B)
        prefix = os.path.join(run_dir, level_name(N_LEVELS, B.shape[1:]))
        save_npz(prefix + '_proj.npz', B=B, nd=ND, pad=pad, nd_diag=DIAG_ND)
        log(f"Projection onto a solenoidal field of the level-{N_LEVELS} result "
            f"(saved {prefix}_proj.npz), {time.time() - t_d:.0f} s")
    Bc = crop_cube(B, pad)
    if final not in diags:             # resuming after all levels were completed
        Bp_final, diags[final] = level_diagnostics(Bc, DIAG_ND, dx_m, TRIM_BOTTOM,
                                                   Bobs=mags[-1], Bobs_raw=mags_raw[-1],
                                                   layer_top=layer_top_index(NZ, dx_m))
    d = diags[final]
    c = d['q']['total']
    extra.update({'SIGMAJ': (c['sigma_J'], 'rms sin(theta), J^2-weighted, inner'),
                  'SIGMAJCW': (c['sigma_J_CW'], 'Sum|J|sin(theta)/Sum|J|, inner'),
                  'FDIV': (c['f_div'], 'rms fractional flux, inner'),
                  'PAD': (pad, 'magnetogram padding used in computation'),
                  'PROJECT': (PROJECTION in ('apply', 'final'), 'solenoidal projection applied')})
    write_cube(OUTPUT_FILE, Bc, dx_m, extra)
    write_cube(POTENTIAL_FILE, Bp_final, dx_m, {'FLUXIMB': (d['flux_imb'], 'net boundary flux removed')})
    kind = ("projected solenoidal field and its potential field"
            if PROJECTION in ('apply', 'final') else "optimised field without projection and its potential field")
    log(f"Written (cropped to {Bc.shape[1]}x{Bc.shape[2]}x{Bc.shape[3]}): {OUTPUT_FILE}, {POTENTIAL_FILE} "
        f"({kind})")

    # --- final diagnostics ---------------------------------------------------
    log("")
    log("=" * 72)
    log("DIAGNOSTICS")
    log("=" * 72)
    log_diagnostics(log, d, "Final field (cropped cube)")
    log(f"  flux through the closed boundary of the cropped cube subtracted for Bpot = {d['flux_imb']:+.4e}")
    log("  (For a solenoidal field the cross term over the full box is 0 and E_J = E - E_pot.)")
    log("")
    log_level_summary(log, diags)
    log(f"Total time {time.time() - t_start:.0f} s")
    log.close()


if __name__ == '__main__':
    main()
