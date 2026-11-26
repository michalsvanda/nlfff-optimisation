#!/usr/bin/env python3
"""
Force-free and solenoidality benchmarks of extrapolated magnetic fields
=======================================================================

For every slice ./NNNN/Bnlfff.fits (and its potential field ./NNNN/Bpot.fits) the
script computes dimensionless quality metrics of the extrapolated field and plots
their time evolution. See benchmarks/README.md for the full description and references.

Metrics (J = curl B, theta = angle between J and B), evaluated in the inner physical
region and separately for "coronal" heights z >= Z_CORONA_MM:

  sigma_J    = sqrt( int |J x B|^2/B^2 dV / int |J|^2 dV )
             = rms of sin(theta) weighted by J^2
  sigma_J_CW = sum |J| sin(theta) / sum |J|
             = sin(theta) weighted by |J| (Wheatland et al. 2000; <CW sin theta> of
               DeRosa et al. 2015)
  f_div      = (Delta/6) sqrt( int |div B|^2 dV / int B^2 dV )
             = rms fractional flux f_i = |div B| Delta / (6|B|) weighted by B^2
               (DeRosa et al. 2015)
  xi         = int |J x B| dV / int ( |(B.grad)B| + |grad(B^2/2)| ) dV
  xi_perp    = the same with only the components perpendicular to B in the denominator

The Lorentz force J x B = (B.grad)B - grad(B^2/2) is the difference of magnetic tension
and magnetic pressure gradient; in a force-free field they cancel. xi measures the
unbalanced part relative to both forces (0 <= xi <= 1; with grad(B^2/2) written as
sum_j B_j grad B_j the identity holds exactly also for the discrete derivatives).
Unlike sigma_J it depends on the magnitude of the currents: a nearly potential field with
weak, randomly oriented currents has a large sigma_J but a small xi. The components of
tension and pressure gradient along B are equal, B.(B.grad)B = B.grad(B^2/2), and always
cancel; xi_perp therefore uses only the perpendicular components (xi <= xi_perp <= 1).

|B| categories (second figure, *_bins.*): in every height layer the percentiles P30 and
P60 of |B| in the inner x, y region are computed and points are classified as weak
(< P30), mid-range (P30 to P60) and strong field (>= P60). sigma_J, sigma_J_CW, xi and
xi_perp are evaluated in every category, for the whole inner region and for coronal heights.

Fourth-order derivatives (COMPUTE_ORDER4): all metrics are recomputed with fourth-order
centred differences at the same points and categories. The truncation error of the
second-order scheme scales as h^2, that of the fourth-order scheme as h^4; the
difference o2 - o4 estimates the discretisation error of the metrics (*_order4.txt).

Round-off check (potential field Bpot.fits): Bpot is the discrete gradient of a
potential and the discrete curl of a discrete gradient vanishes, so the results for
Bpot show only round-off (float32), not the discretisation error. xi_pot and
eta = sqrt( int |J|^2 (Bnlfff) / int |J|^2 (Bpot) ) at the same points are saved (text only);
the |B| categories for Bpot are taken from Bnlfff.

Grid and integration region
---------------------------
* Uniform grid, dx = dy = dz; x, y as in plot_3D_field.py, z = arange(nz) * dx.
* Derivatives: second-order centred differences inside, one-sided second order at the
  edges (fourth order optionally, see above).
* Integration (axis order Z, Y, X): x, y in [ND, n - ND), z in [TRIM_BOTTOM, nz - ND);
  coronal region: the same x, y and z in [k_c, nz - ND), where k_c is the first layer
  with height z >= Z_CORONA_MM (height of layer k is k * dz, dz in Mm = dx * L0_MM).
  Derivatives are computed from the whole (cropped) cube, so the region boundary limits
  only the integration, not the derivatives.
* To save memory the cube is cropped on reading to the integration region plus
  DERIV_MARGIN points; the result is identical to derivatives on the full grid.

Data format (as plot_3D_field.py)
---------------------------------
* File ./NNNN/Bnlfff.fits (FILE_PATTERN), data in the primary HDU.
* Array shape (3, Y, X, Z) or (Y, X, Z, 3); component 0 = By, 1 = Bx, 2 = Bz, stored
  with the opposite sign. The metrics do not depend on the sign or the component order.
* After conversion Bx, By, Bz have shape (nz, ny, nx), i.e. axis order (Z, Y, X).
* Time axis: T_target = arange(300)/100 - 1, the cube with index i corresponds to T_target[i].
"""

import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from astropy.io import fits

try:
    from scipy.integrate import trapezoid
except ImportError:  # older SciPy
    from scipy.integrate import trapz as trapezoid


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
T_TARGET = np.arange(300) / 100 - 1.0               # time axis
X_TARGET = (np.arange(768) - (768 / 2)) / (768 / 3)  # horizontal axis (normalised), step 1/256

EXPECTED_SHAPE = (384, 768, 768)                     # (nz, ny, nx) of the finest multigrid level
ND = 40                                              # buffer layer of the extrapolation (sides + top)
TRIM_BOTTOM = 2                                      # excluded layers at the lower boundary
Z_CORONA_MM = 5.0                                    # lower limit of the "coronal" region [Mm]; None = off
L0_MM = 70.0                                         # 1 normalised length unit in Mm

# |B| categories for the second figure: percentiles of |B| are computed in every height separately
BIN_PERCENTILES = (30.0, 60.0)                       # boundaries weak | mid-range | strong
BIN_NAMES = ('weak field', 'mid-range field', 'strong field')
BIN_METRIC = 'sigma_J'                               # plotted indicator: 'sigma_J' or 'sigma_J_CW'

REQUESTED_INDICES = list(range(50, 250))            # used elements of the time axis
OUTPUT_BASE = 'B_metrics'                            # creates B_metrics.npz, .txt, .pdf, .png
FILE_PATTERN = './{idx:04d}/Bnlfff.fits'             # extrapolated field of a slice
POT_PATTERN = './{idx:04d}/Bpot.fits'                # its potential field (round-off check)
COMPUTE_POTENTIAL = True                             # round-off check with Bpot.fits
COMPUTE_ORDER4 = True                                # metrics also with fourth-order derivatives
DERIV_MARGIN = 2                                     # crop margin (points) needed for fourth order


# ---------------------------------------------------------------------------
# Integration region
# ---------------------------------------------------------------------------
def inner_region(shape):
    """Inner physical region in axis order (Z, Y, X)."""
    nz, ny, nx = shape
    return (slice(TRIM_BOTTOM, nz - ND), slice(ND, ny - ND), slice(ND, nx - ND))


def corona_region(region, z):
    """Inner region restricted to heights z >= Z_CORONA_MM (z in normalised
    units of the full grid). Returns None if switched off or empty."""
    if Z_CORONA_MM is None:
        return None
    k_c = int(np.searchsorted(z * L0_MM, Z_CORONA_MM - 1e-9))
    k_c = max(k_c, region[0].start)
    if region[0].stop - k_c < 3:
        return None
    return (slice(k_c, region[0].stop),) + tuple(region[1:])


def crop_with_margin(region, shape, margin=1):
    """Integration region extended by `margin` points (within the array bounds)."""
    return tuple(slice(max(s.start - margin, 0), min(s.stop + margin, n))
                 for s, n in zip(region, shape))


def relative_region(region, crop):
    """Integration region expressed in indices of the cropped array."""
    return tuple(slice(r.start - c.start, r.stop - c.start) for r, c in zip(region, crop))


# ---------------------------------------------------------------------------
# Reading the data
# ---------------------------------------------------------------------------
def load_B(filename):
    """
    Read the cube B, convert it to (Bx, By, Bz) with axis order (Z, Y, X) as in
    plot_3D_field.py and crop it right away to the integration region + margin.
    Returns (Bx, By, Bz, full_shape, crop).
    """
    with fits.open(filename) as hdul:
        b_raw = hdul[0].data

        if b_raw.ndim == 4 and b_raw.shape[0] == 3:
            comps = (b_raw[1, :, :, :], b_raw[0, :, :, :], b_raw[2, :, :, :])
        elif b_raw.ndim == 4 and b_raw.shape[-1] == 3:
            comps = (b_raw[:, :, :, 1], b_raw[:, :, :, 0], b_raw[:, :, :, 2])
        else:
            raise ValueError(
                f"Unsupported data shape in {filename}: {b_raw.shape}. "
                "Expected (3, Y, X, Z) or (Y, X, Z, 3).")

        views = [np.transpose(c, [2, 0, 1]) for c in comps]   # (Z, Y, X), no copy
        full_shape = views[0].shape
        crop = crop_with_margin(inner_region(full_shape), full_shape, margin=DERIV_MARGIN)

        out = []
        for v in views:
            a = np.array(v[crop], dtype=np.float64)           # copy of the cropped part only
            np.negative(a, out=a)
            out.append(a)

    Bx, By, Bz = out
    return Bx, By, Bz, full_shape, crop


def make_coords(nz, ny, nx):
    """Uniform grid dx = dy = dz in normalised units."""
    x = np.linspace(X_TARGET.min(), X_TARGET.max(), nx)
    y = np.linspace(X_TARGET.min(), X_TARGET.max(), ny)
    dx = x[1] - x[0]
    z = np.arange(nz) * dx
    return z, y, x


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------
AX_Z, AX_Y, AX_X = 0, 1, 2


def _deriv(f, coord, axis, order=2):
    """Partial derivative on a uniform grid.
    order = 2: second-order centred differences inside, one-sided second order at the edges.
    order = 4: fourth-order centred differences (f[i-2] - 8f[i-1] + 8f[i+1] - f[i+2]) / 12h
               at points with two neighbours on each side, otherwise as order = 2.
    The integration region is at least DERIV_MARGIN points from the edge of the cropped
    array, so the selected order is always used inside it."""
    g = np.gradient(f, coord, axis=axis, edge_order=2)
    if order == 4 and f.shape[axis] >= 5:
        h = coord[1] - coord[0]
        n = f.shape[axis]
        def sl(a, b):
            idx = [slice(None)] * f.ndim
            idx[axis] = slice(a, n + b if b <= 0 else b)
            return tuple(idx)
        inner = g[sl(2, -2)]
        np.subtract(f[sl(0, -4)], f[sl(4, 0)], out=inner)    # f[i-2] - f[i+2]
        inner += 8.0 * (f[sl(3, -1)] - f[sl(1, -3)])        # + 8 (f[i+1] - f[i-1])
        inner /= 12.0 * h
    return g


def integrate_volume(f, z, y, x, region, label=''):
    """int f d^3r by the trapezoidal rule over the region `region` (Z, Y, X).
    Infinite / NaN values of the integrand are replaced by zero (with a warning)."""
    f = f[region]
    zi, yi, xi = z[region[0]], y[region[1]], x[region[2]]
    bad = ~np.isfinite(f)
    n_bad = int(bad.sum())
    if n_bad:
        print(f"   WARNING: {n_bad} infinite/NaN values in the integrand {label}, replaced by 0.")
        f = np.where(bad, 0.0, f)
    fz = trapezoid(trapezoid(f, xi, axis=AX_X), yi, axis=AX_Y)
    return float(trapezoid(fz, zi, axis=AX_Z))


def field_categories(B2, region):
    """
    |B| categories defined by percentiles in every height separately: in every layer z
    the percentiles BIN_PERCENTILES are computed from |B| in the inner x, y region of
    the layer. Returns an int8 array of the shape of B2: 0 = weak, 1 = mid-range,
    2 = strong, -1 outside the horizontal inner region.
    """
    cat = np.full(B2.shape, -1, dtype=np.int8)
    xy = (slice(None),) + tuple(region[1:])
    layer = B2[xy]                                         # (nz, ny_in, nx_in)
    p = np.percentile(layer.reshape(layer.shape[0], -1), BIN_PERCENTILES, axis=1)  # (2, nz) v B²
    c = np.zeros(layer.shape, dtype=np.int8)
    for k, pk in enumerate(p, start=1):
        c[layer >= pk[:, None, None]] = k
    cat[xy] = c
    return cat


def compute_metrics(Bx, By, Bz, z, y, x, regions, cat=None, order=2):
    """
    For every region in the list `regions` return a dict with
      sigma_J, sigma_J_CW, f_div, xi, xi_perp   (whole region)
      bins_sigma_J, bins_sigma_J_CW, bins_xi    (|B| categories: weak, mid-range, strong)
      int_J2, bins_int_J2                       (int |J|^2 dV, for the ratio eta)
    and the category array `cat`. The categories are determined from |B| of this field
    unless given (for the potential field the categories of the extrapolated field are
    passed, so that the same points are compared).

    xi = ∫|J×B| dV / ∫(|(B·∇)B| + |∇(B²/2)|) dV, where ∇(B²/2) = Σ_j B_j ∇B_j.
    With this form of the pressure term J x B = (B.grad)B - grad(B^2/2) holds exactly
    also for discrete derivatives and 0 <= xi <= 1.
    """
    def integ(f, label, mask=None):
        g = f if mask is None else np.where(mask, f, 0.0)
        return [integrate_volume(g, z, y, x, r, label=label) for r in regions]

    # --- all derivatives d_i B_j one by one: J, div B, |(B.grad)B|^2, grad(B^2/2) -------------
    Bc = (Bx, By, Bz)
    coords = ((x, AX_X), (y, AX_Y), (z, AX_Z))
    J = [np.zeros_like(Bx) for _ in range(3)]
    P = [np.zeros_like(Bx) for _ in range(3)]
    T2 = np.zeros_like(Bx)
    div = np.zeros_like(Bx)
    for j in range(3):
        g = [_deriv(Bc[j], c, a, order) for c, a in coords]   # ∂_x B_j, ∂_y B_j, ∂_z B_j
        div += g[j]
        Tj = Bx * g[0]; Tj += By * g[1]; Tj += Bz * g[2]       # ((B·∇)B)_j
        T2 += Tj * Tj
        del Tj
        for i in range(3):
            P[i] += Bc[j] * g[i]                               # (∇(B²/2))_i
        if j == 0:                                             # J = ∇×B
            J[1] += g[2]; J[2] -= g[1]
        elif j == 1:
            J[2] += g[0]; J[0] -= g[2]
        else:
            J[0] += g[1]; J[1] -= g[0]
        del g

    div *= div
    int_div2 = integ(div, '|div B|^2')
    del div
    # |(B.grad)B| + |grad(B^2/2)| and the same for the components perpendicular to B: the
    # components along B are equal for tension and pressure, B.(B.grad)B = B.grad(B^2/2), and always cancel
    B2 = Bx * Bx + By * By + Bz * Bz
    P2 = P[0] * P[0] + P[1] * P[1] + P[2] * P[2]
    PB = P[0] * Bx; PB += P[1] * By; PB += P[2] * Bz
    del P
    np.multiply(PB, PB, out=PB)
    np.divide(PB, B2, out=PB, where=B2 > 0)                   # (component along B)^2
    PB[~(B2 > 0)] = 0.0
    denom = np.sqrt(P2) + np.sqrt(T2)
    np.subtract(P2, PB, out=P2); np.maximum(P2, 0.0, out=P2); np.sqrt(P2, out=P2)
    np.subtract(T2, PB, out=T2); np.maximum(T2, 0.0, out=T2); np.sqrt(T2, out=T2)
    denom_perp = P2 + T2                                       # |(B·∇)B|⊥ + |∇(B²/2)|⊥
    del P2, T2, PB

    Jx, Jy, Jz = J
    del J
    J2 = Jx * Jx + Jy * Jy + Jz * Jz
    num = Jy * Bz - Jz * By
    num *= num
    tmp = Jz * Bx - Jx * Bz
    num += tmp * tmp
    tmp = Jx * By - Jy * Bx
    num += tmp * tmp
    del Jx, Jy, Jz, tmp
    jxb = np.sqrt(num)                                         # |J×B|

    # --- |J_perp|^2 = |(curl B) x B|^2 / B^2  (set to zero at points with B = 0) ------------
    int_B2 = integ(B2, 'B^2')
    np.divide(num, B2, out=num, where=B2 > 0)
    num[~(B2 > 0)] = 0.0
    if cat is None:
        cat = field_categories(B2, regions[0])
    del B2

    int_J2 = integ(J2, '|curl B|^2')
    int_Jperp2 = integ(num, '|(curl B) x B|^2 / B^2')
    int_jxb = integ(jxb, '|J x B|')
    int_den = integ(denom, '|(B.grad)B| + |grad B^2/2|')
    int_denp = integ(denom_perp, 'perpendicular forces')
    absJ = np.sqrt(J2)
    Jperp = np.sqrt(num)                                   # |J| sin θ = |J×B|/|B|
    sum_J = [float(absJ[r].sum()) for r in regions]
    sum_Jperp = [float(Jperp[r].sum()) for r in regions]

    # --- |B| categories ----------------------------------------------------------
    nb = len(BIN_NAMES)
    shape = (len(regions), nb)
    bJ2, bJp2, bsJ, bsJp, bjxb, bden, bdenp = (np.zeros(shape) for _ in range(7))
    for c in range(nb):
        m = cat == c
        bJ2[:, c] = integ(J2, f'|curl B|^2 [{BIN_NAMES[c]}]', m)
        bJp2[:, c] = integ(num, f'|J_perp|^2 [{BIN_NAMES[c]}]', m)
        bjxb[:, c] = integ(jxb, f'|J x B| [{BIN_NAMES[c]}]', m)
        bden[:, c] = integ(denom, f'forces [{BIN_NAMES[c]}]', m)
        bdenp[:, c] = integ(denom_perp, f'perp. forces [{BIN_NAMES[c]}]', m)
        for i, r in enumerate(regions):
            mr = m[r]
            bsJ[i, c] = float(absJ[r][mr].sum())
            bsJp[i, c] = float(Jperp[r][mr].sum())
    del J2, num, absJ, Jperp, jxb, denom, denom_perp

    # --- metrics -------------------------------------------------------------
    delta = (abs(x[1] - x[0]) * abs(y[1] - y[0]) * abs(z[1] - z[0])) ** (1.0 / 3.0)
    results = []
    for i in range(len(regions)):
        f_div = delta / 6.0 * np.sqrt(int_div2[i] / int_B2[i]) if int_B2[i] > 0 else np.nan
        # For a current-free field (at round-off level) both sigmas are 0/0.
        if int_J2[i] * delta**2 > 1e-12 * int_B2[i]:
            sigma_J = np.sqrt(int_Jperp2[i] / int_J2[i])
            sigma_J_CW = sum_Jperp[i] / sum_J[i]
        else:
            sigma_J = sigma_J_CW = np.nan
        xi = int_jxb[i] / int_den[i] if int_den[i] > 0 else np.nan
        xi_perp = int_jxb[i] / int_denp[i] if int_denp[i] > 0 else np.nan
        with np.errstate(invalid='ignore', divide='ignore'):
            b_sJ = np.where(bJ2[i] > 0, np.sqrt(bJp2[i] / bJ2[i]), np.nan)
            b_sCW = np.where(bsJ[i] > 0, bsJp[i] / bsJ[i], np.nan)
            b_xi = np.where(bden[i] > 0, bjxb[i] / bden[i], np.nan)
            b_xip = np.where(bdenp[i] > 0, bjxb[i] / bdenp[i], np.nan)
        results.append(dict(sigma_J=sigma_J, sigma_J_CW=sigma_J_CW, f_div=f_div, xi=xi,
                            xi_perp=xi_perp,
                            bins_sigma_J=b_sJ, bins_sigma_J_CW=b_sCW, bins_xi=b_xi,
                            bins_xi_perp=b_xip,
                            int_J2=int_J2[i], bins_int_J2=bJ2[i].copy()))
    return results, cat


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
SCALARS = ('sigma_J', 'sigma_J_CW', 'f_div', 'xi', 'xi_perp', 'int_J2', 'eta')
BINNED = ('bins_sigma_J', 'bins_sigma_J_CW', 'bins_xi', 'bins_xi_perp', 'bins_int_J2', 'bins_eta')
# extrapolation (2nd and 4th order derivatives) / potential field, whole region / z >= Z_CORONA_MM
SETS = ('all', 'cor', 'pot_all', 'pot_cor', 'all4', 'cor4')


def new_results():
    """{set: {quantity: array}}; scalars of length T_TARGET, categories (3, len T)."""
    out = {}
    for key in SETS:
        d = {q: np.full(T_TARGET.shape, np.nan) for q in SCALARS}
        d.update({q: np.full((len(BIN_NAMES),) + T_TARGET.shape, np.nan) for q in BINNED})
        out[key] = d
    return out


def store(res, key, idx, vals):
    for q in SCALARS:
        if q in vals:
            res[key][q][idx] = vals[q]
    for q in BINNED:
        if q in vals:
            res[key][q][:, idx] = vals[q]


def update_eta(res, idx):
    """eta = sqrt(int |J|^2 of the extrapolation / int |J|^2 of the potential field) at the same points."""
    for key in ('all', 'cor'):
        p = 'pot_' + key
        with np.errstate(invalid='ignore', divide='ignore'):
            res[key]['eta'][idx] = np.sqrt(res[key]['int_J2'][idx] / res[p]['int_J2'][idx])
            res[key]['bins_eta'][:, idx] = np.sqrt(res[key]['bins_int_J2'][:, idx]
                                                   / res[p]['bins_int_J2'][:, idx])


def save_results(out_base, requested_indices, res, done_mask, k_corona):
    useful = np.zeros(T_TARGET.shape, dtype=bool)
    useful[requested_indices] = True
    suffix = {'all': '', 'cor': '_corona', 'pot_all': '_pot', 'pot_cor': '_pot_corona',
              'all4': '_o4', 'cor4': '_o4_corona'}

    np.savez(out_base + '.npz',
             T_target=T_TARGET,
             requested_indices=np.asarray(requested_indices),
             useful_mask=useful,          # elements corresponding to requested_indices
             computed_mask=done_mask,     # elements that were actually computed
             **{q + suffix[k]: res[k][q] for k in SETS for q in SCALARS + BINNED
                if not (k not in ('all', 'cor') and q in ('eta', 'bins_eta'))},
             bin_names=np.array(BIN_NAMES), bin_percentiles=np.array(BIN_PERCENTILES),
             z_corona_mm=np.nan if Z_CORONA_MM is None else Z_CORONA_MM,
             k_corona=-1 if k_corona is None else k_corona,
             nd=ND, trim_bottom=TRIM_BOTTOM)

    idx = np.asarray(requested_indices)
    a, c = res['all'], res['cor']
    zc = ('off' if k_corona is None else
          f'z >= {Z_CORONA_MM} Mm, i.e. layers z in [{k_corona}, nz-{ND})')
    common = (f'inner region: x,y in [{ND}, n-{ND}), z in [{TRIM_BOTTOM}, nz-{ND}), dx=dy=dz\n'
              f'coronal region (_cor): same x,y; {zc}')

    q3 = ('sigma_J', 'sigma_J_CW', 'f_div')
    table = np.column_stack([idx, T_TARGET[idx]] + [a[q][idx] for q in q3] + [c[q][idx] for q in q3])
    header = ('index  T_target  sigma_J  sigma_J_CW  f_div  sigma_J_cor  sigma_J_CW_cor  f_div_cor\n'
              'sigma_J    = sqrt( int |(curl B) x B|^2 / B^2 dV / int |curl B|^2 dV )\n'
              'sigma_J_CW = sum |J| sin(theta) / sum |J|   (Sigma_J z NLFFFquality.log)\n'
              'f_div      = (Delta/6) * sqrt( int |div B|^2 dV / int B^2 dV )\n' + common)
    np.savetxt(out_base + '.txt', table, header=header, fmt=['%5d', '%8.2f'] + ['%.8e'] * 6)

    short = ('weak', 'mid', 'strong')
    p1, p2 = BIN_PERCENTILES
    catdef = (f'|B| categories by percentiles in every height z separately: weak < P{p1:g}, '
              f'P{p1:g} <= mid < P{p2:g}, strong >= P{p2:g}\n')

    cols, names = [idx, T_TARGET[idx]], ['index', 'T_target']
    for key, suf in (('all', ''), ('cor', '_cor')):
        for q, qn in (('bins_sigma_J', 'sigma_J'), ('bins_sigma_J_CW', 'sigma_J_CW')):
            for b in range(len(BIN_NAMES)):
                cols.append(res[key][q][b, idx])
                names.append(f'{qn}_{short[b]}{suf}')
    np.savetxt(out_base + '_bins.txt', np.column_stack(cols),
               header='  '.join(names) + '\n' + catdef + common,
               fmt=['%5d', '%8.2f'] + ['%.8e'] * (len(cols) - 2))

    cols, names = [idx, T_TARGET[idx]], ['index', 'T_target']
    for key, q, lab in (('all', 'xi', 'xi'), ('cor', 'xi', 'xi_cor'),
                        ('all', 'xi_perp', 'xi_perp'), ('cor', 'xi_perp', 'xi_perp_cor'),
                        ('pot_all', 'xi', 'xi_pot'), ('pot_cor', 'xi', 'xi_pot_cor'),
                        ('all', 'eta', 'eta'), ('cor', 'eta', 'eta_cor'),
                        ('pot_all', 'sigma_J', 'sigma_J_pot'), ('pot_cor', 'sigma_J', 'sigma_J_pot_cor')):
        cols.append(res[key][q][idx]); names.append(lab)
    for key, suf in (('all', ''), ('cor', '_cor')):
        for q, qn in (('bins_xi', 'xi'), ('bins_xi_perp', 'xi_perp'), ('bins_eta', 'eta')):
            for b in range(len(BIN_NAMES)):
                cols.append(res[key][q][b, idx]); names.append(f'{qn}_{short[b]}{suf}')
        for b in range(len(BIN_NAMES)):
            cols.append(res['pot_' + key]['bins_xi'][b, idx]); names.append(f'xi_pot_{short[b]}{suf}')
    header = ('  '.join(names) + '\n'
              'xi      = int |J x B| dV / int ( |(B.grad)B| + |grad(B^2/2)| ) dV,  grad(B^2/2) = sum_j B_j grad B_j\n'
              'xi_perp = int |J x B| dV / int ( |(B.grad)B|_perp + |grad(B^2/2)|_perp ) dV  (perpendicular components only;\n'
              '          the components along B are equal for tension and pressure and always cancel in J x B)\n'
              'eta = sqrt( int |J|^2 dV (Bnlfff) / int |J|^2 dV (Bpot) ) at the same points\n'
              '_pot = the same for the potential field Bpot.fits: round-off check (Bpot is a discrete gradient,\n'
              '       its discrete curl vanishes; the discretisation error is not tested); |B| categories from Bnlfff\n'
              + catdef + common)
    np.savetxt(out_base + '_xi.txt', np.column_stack(cols), header=header,
               fmt=['%5d', '%8.2f'] + ['%.8e'] * (len(cols) - 2))

    if COMPUTE_ORDER4:
        cols, names = [idx, T_TARGET[idx]], ['index', 'T_target']
        for key2, key4, suf in (('all', 'all4', ''), ('cor', 'cor4', '_cor')):
            for q in ('sigma_J', 'sigma_J_CW', 'f_div', 'xi', 'xi_perp'):
                cols += [res[key2][q][idx], res[key4][q][idx]]
                names += [f'{q}{suf}_o2', f'{q}{suf}_o4']
        for key4, suf in (('all4', ''), ('cor4', '_cor')):
            for q, qn in (('bins_xi', 'xi'), ('bins_sigma_J', 'sigma_J')):
                for b in range(len(BIN_NAMES)):
                    cols.append(res[key4][q][b, idx]); names.append(f'{qn}_{short[b]}{suf}_o4')
        header = ('  '.join(names) + '\n'
                  '_o2 / _o4 = derivatives by 2nd / 4th order centred differences (same points, same categories)\n'
                  'the difference o2 - o4 estimates the discretisation error of the 2nd-order metrics\n'
                  + catdef + common)
        np.savetxt(out_base + '_order4.txt', np.column_stack(cols), header=header,
                   fmt=['%5d', '%8.2f'] + ['%.8e'] * (len(cols) - 2))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _setup_plot_style():
    plt.rcParams["axes.formatter.use_mathtext"] = True
    plt.rcParams.update({'font.size': 18})


def _zlab():
    return f'z ≥ {Z_CORONA_MM:g} Mm' if Z_CORONA_MM is not None else ''


def plot_results(out_base, res, done_mask):
    """Six lines in one figure: force-free metrics on the left axis, solenoidality on
    the right axis; dark colours = whole inner region, light colours = coronal heights."""
    t = T_TARGET[done_mask]
    sJ, sCW, fd = (res['all'][q][done_mask] for q in ('sigma_J', 'sigma_J_CW', 'f_div'))
    sJc, sCWc, fdc = (res['cor'][q][done_mask] for q in ('sigma_J', 'sigma_J_CW', 'f_div'))
    have_cor = np.isfinite(sJc).any() or np.isfinite(fdc).any()

    _setup_plot_style()
    fig, ax1 = plt.subplots(figsize=(11, 6.5))
    c1, c1c = 'tab:blue', 'tab:cyan'
    c2, c2c = 'tab:red', 'tab:orange'
    zlab = _zlab()

    handles = []
    handles.append(ax1.plot(t, sJ, color=c1, linewidth=2.0,
                            label=r'$\sigma_J$ (rms, $J^2$-weighted), all heights')[0])
    handles.append(ax1.plot(t, sCW, color=c1, linewidth=2.0, linestyle=':',
                            label=r'$\sigma_J^{\rm CW}$ ($|J|$-weighted), all heights')[0])
    if have_cor:
        handles.append(ax1.plot(t, sJc, color=c1c, linewidth=2.0,
                                label=r'$\sigma_J$, ' + zlab)[0])
        handles.append(ax1.plot(t, sCWc, color=c1c, linewidth=2.0, linestyle=':',
                                label=r'$\sigma_J^{\rm CW}$, ' + zlab)[0])
    ax1.set_xlabel('T [normalised]')
    ax1.set_ylabel(r'$\sigma_J$', color=c1)
    ax1.tick_params(axis='y', labelcolor=c1)

    ax2 = ax1.twinx()
    handles.append(ax2.plot(t, fd, color=c2, linewidth=2.0, linestyle='--',
                            label=r'$f_{\rm div}$ (solenoidality), all heights')[0])
    if have_cor:
        handles.append(ax2.plot(t, fdc, color=c2c, linewidth=2.0, linestyle='--',
                                label=r'$f_{\rm div}$, ' + zlab)[0])
    ax2.set_ylabel(r'$f_{\rm div}$', color=c2)
    ax2.tick_params(axis='y', labelcolor=c2)

    if t.size:
        ax1.set_xlim(t.min(), t.max())
    if have_cor:                     # sloupce legendy: σ_J | σ_J^CW | f_div
        handles = [handles[i] for i in (0, 2, 1, 3, 4, 5)]
    ax1.grid(alpha=0.3)
    nrow = 2 if have_cor else 1
    fig.legend(handles=handles, loc='lower center', fontsize=12, ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07 * nrow, 1, 1))
    fig.savefig(out_base + '.pdf', format='PDF')
    fig.savefig(out_base + '.png', format='PNG', dpi=150)
    plt.close(fig)


BIN_COLORS = ('tab:green', 'tab:orange', 'tab:purple')


def plot_bins(out_base, res, done_mask):
    """Second figure: force-free mismatch (BIN_METRIC) in the |B| categories
    weak / mid-range / strong field; solid lines = whole inner region,
    dashed = coronal heights."""
    t = T_TARGET[done_mask]
    q = 'bins_' + BIN_METRIC
    a = res['all'][q][:, done_mask]
    c = res['cor'][q][:, done_mask]
    have_cor = np.isfinite(c).any()
    zlab = _zlab()
    sym = r'$\sigma_J$' if BIN_METRIC == 'sigma_J' else r'$\sigma_J^{\rm CW}$'

    _setup_plot_style()
    fig, ax = plt.subplots(figsize=(11, 6.5))
    handles = []
    for b, (name, col) in enumerate(zip(BIN_NAMES, BIN_COLORS)):
        handles.append(ax.plot(t, a[b], color=col, linewidth=2.0, label=f'{name}, all heights')[0])
        if have_cor:
            handles.append(ax.plot(t, c[b], color=col, linewidth=2.0, linestyle='--',
                                   label=f'{name}, {zlab}')[0])
    p1, p2 = BIN_PERCENTILES
    ax.set_xlabel('T [normalised]')
    ax.set_ylabel(sym + ' (force-free mismatch)')
    ax.set_title(f'|B| percentiles per height: weak < P{p1:g}, mid-range P{p1:g}–P{p2:g}, '
                 f'strong ≥ P{p2:g}', fontsize=13)
    if t.size:
        ax.set_xlim(t.min(), t.max())
    ax.grid(alpha=0.3)
    nrow = 2 if have_cor else 1
    fig.legend(handles=handles, loc='lower center', fontsize=12, ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07 * nrow, 1, 1))
    fig.savefig(out_base + '_bins.pdf', format='PDF')
    fig.savefig(out_base + '_bins.png', format='PNG', dpi=150)
    plt.close(fig)


def plot_xi(out_base, res, done_mask):
    """Third figure: metric sensitive to the magnitude of the currents.
    (a) xi for the whole region and coronal heights (2nd-order derivatives solid, 4th-order dotted),
        grey: round-off check from the potential field;
    (b) xi in the |B| categories (2nd order)."""
    t = T_TARGET[done_mask]
    zlab = _zlab()
    have_cor = np.isfinite(res['cor']['xi'][done_mask]).any()
    have_pot = np.isfinite(res['pot_all']['xi'][done_mask]).any()
    have_o4 = np.isfinite(res['all4']['xi'][done_mask]).any()

    _setup_plot_style()
    plt.rcParams.update({'font.size': 15})
    fig, axs = plt.subplots(2, 1, figsize=(11, 10), sharex=True)

    ax = axs[0]
    ax.plot(t, res['all']['xi'][done_mask], color='tab:blue', lw=2, label=r'$\xi$, all heights')
    if have_cor:
        ax.plot(t, res['cor']['xi'][done_mask], color='tab:cyan', lw=2, label=r'$\xi$, ' + zlab)
    if have_o4:
        ax.plot(t, res['all4']['xi'][done_mask], color='tab:blue', lw=2, ls=':',
                label=r'$\xi$, 4th-order derivatives, all heights')
        if have_cor:
            ax.plot(t, res['cor4']['xi'][done_mask], color='tab:cyan', lw=2, ls=':',
                    label=r'$\xi$, 4th-order derivatives, ' + zlab)
    if have_pot:
        ax.plot(t, res['pot_all']['xi'][done_mask], color='0.35', lw=1.5, ls='--',
                label=r'$\xi$ of $B_{\rm pot}$ (round-off check), all heights')
        if have_cor:
            ax.plot(t, res['pot_cor']['xi'][done_mask], color='0.65', lw=1.5, ls='--',
                    label=r'$\xi$ of $B_{\rm pot}$ (round-off check), ' + zlab)
    ax.set_ylabel(r'$\xi$')
    ax.set_title(r'$\xi=\int|J\times B|\,/\int(|(B\cdot\nabla)B|+|\nabla B^2/2|)$', fontsize=14)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=11, loc='best')

    ax = axs[1]
    for b, (name, col) in enumerate(zip(BIN_NAMES, BIN_COLORS)):
        ax.plot(t, res['all']['bins_xi'][b, done_mask], color=col, lw=2, label=f'{name}, all heights')
        if have_cor:
            ax.plot(t, res['cor']['bins_xi'][b, done_mask], color=col, lw=2, ls='--',
                    label=f'{name}, {zlab}')
    ax.set_ylabel(r'$\xi$ by |B| category')
    ax.set_xlabel('T [normalised]')
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=11, ncol=3, loc='best')
    if t.size:
        ax.set_xlim(t.min(), t.max())

    fig.tight_layout()
    fig.savefig(out_base + '_xi.pdf', format='PDF')
    fig.savefig(out_base + '_xi.png', format='PNG', dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    # The result arrays have the same length as the time axis T_target;
    # only the elements at REQUESTED_INDICES are used, the others are NaN.
    res = new_results()
    done = np.zeros(T_TARGET.shape, dtype=bool)
    k_corona = None

    for idx in REQUESTED_INDICES:
        filename = FILE_PATTERN.format(idx=idx)
        potname = POT_PATTERN.format(idx=idx)
        t0 = time.time()
        try:
            Bx, By, Bz, full_shape, crop = load_B(filename)
        except FileNotFoundError:
            print(f"[{idx:4d}] File {filename} not found, skipping.")
            continue

        if full_shape != EXPECTED_SHAPE:
            print(f"   WARNING: the cube has shape {full_shape}, expected {EXPECTED_SHAPE} "
                  f"(nz, ny, nx). Zkontroluj ND = {ND}.")
        region = inner_region(full_shape)
        if any(s.stop - s.start < 3 for s in region):
            print(f"[{idx:4d}] Inner region {region} is too small, skipping.")
            continue

        z_full, y, x = make_coords(*full_shape)
        cregion = corona_region(region, z_full)
        if cregion is None and Z_CORONA_MM is not None:
            print(f"   WARNING: the coronal region z >= {Z_CORONA_MM} Mm is empty or too small.")
        k_corona = None if cregion is None else cregion[0].start
        z, y, x = z_full[crop[0]], y[crop[1]], x[crop[2]]
        regions = [relative_region(region, crop)]
        if cregion is not None:
            regions.append(relative_region(cregion, crop))

        n_bad_B = sum(int((~np.isfinite(c)).sum()) for c in (Bx, By, Bz))
        if n_bad_B:
            print(f"   WARNING: the cube contains {n_bad_B} NaN/inf values of B.")

        out, cat = compute_metrics(Bx, By, Bz, z, y, x, regions)
        for key, vals in zip(('all', 'cor'), out):
            store(res, key, idx, vals)
        out4 = None
        if COMPUTE_ORDER4:                     # same points and categories, 4th-order derivatives
            out4, _ = compute_metrics(Bx, By, Bz, z, y, x, regions, cat=cat, order=4)
            for key, vals in zip(('all4', 'cor4'), out4):
                store(res, key, idx, vals)
        del Bx, By, Bz

        # round-off check: the same for the potential field, categories from the extrapolated field
        out_p = None
        if COMPUTE_POTENTIAL:
            try:
                Px, Py, Pz, pshape, pcrop = load_B(potname)
                if pshape != full_shape:
                    raise ValueError(f"shape {pshape} differs from {full_shape}")
                out_p, _ = compute_metrics(Px, Py, Pz, z, y, x, regions, cat=cat)
                del Px, Py, Pz
                for key, vals in zip(('pot_all', 'pot_cor'), out_p):
                    store(res, key, idx, vals)
                update_eta(res, idx)
            except (FileNotFoundError, ValueError) as e:
                print(f"   WARNING: potential field {potname} not used ({e}).")
        del cat
        done[idx] = True

        o = out[0]
        msg = (f"[{idx:4d}] T = {T_TARGET[idx]:+.2f}  sigma_J = {o['sigma_J']:.4e}  "
               f"sigma_J_CW = {o['sigma_J_CW']:.4e}  f_div = {o['f_div']:.4e}  xi = {o['xi']:.4e}  "
               f"xi_perp = {o['xi_perp']:.4e}")
        if len(out) > 1:
            oc = out[1]
            msg += (f"  | z ≥ {Z_CORONA_MM:g} Mm (from layer {k_corona}): sigma_J = {oc['sigma_J']:.4e}  "
                    f"sigma_J_CW = {oc['sigma_J_CW']:.4e}  f_div = {oc['f_div']:.4e}  xi = {oc['xi']:.4e}")
        print(msg + f"  ({time.time() - t0:.1f} s)")
        q = 'bins_' + BIN_METRIC
        print('       ' + BIN_METRIC + ' weak / mid-range / strong: '
              + ' / '.join(f'{v:.4f}' for v in o[q])
              + ('' if len(out) == 1 else
                 f"  | z ≥ {Z_CORONA_MM:g} Mm: " + ' / '.join(f'{v:.4f}' for v in out[1][q])))
        if out4 is not None:
            print(f"       4th order: sigma_J = {out4[0]['sigma_J']:.4e}  xi = {out4[0]['xi']:.4e}  "
                  f"xi_perp = {out4[0]['xi_perp']:.4e}  f_div = {out4[0]['f_div']:.4e}"
                  + ('' if len(out4) == 1 else
                     f"  | z ≥ {Z_CORONA_MM:g} Mm: sigma_J = {out4[1]['sigma_J']:.4e}  "
                     f"xi = {out4[1]['xi']:.4e}  xi_perp = {out4[1]['xi_perp']:.4e}"))
        if out_p is not None:
            print(f"       round-off check (Bpot): xi = {out_p[0]['xi']:.4e}, "
                  f"eta = {res['all']['eta'][idx]:.2f}"
                  + ('' if len(out_p) == 1 else
                     f"  | z ≥ {Z_CORONA_MM:g} Mm: xi = {out_p[1]['xi']:.4e}, "
                     f"eta = {res['cor']['eta'][idx]:.2f}"))

        # save after every slice, so that finished results are not lost on interruption
        save_results(OUTPUT_BASE, REQUESTED_INDICES, res, done, k_corona)

    save_results(OUTPUT_BASE, REQUESTED_INDICES, res, done, k_corona)
    plot_results(OUTPUT_BASE, res, done)
    plot_bins(OUTPUT_BASE, res, done)
    plot_xi(OUTPUT_BASE, res, done)
    print(f"Done: {int(done.sum())}/{len(REQUESTED_INDICES)} cubes, results in "
          f"{OUTPUT_BASE}.npz/.txt, {OUTPUT_BASE}_bins.txt, {OUTPUT_BASE}_xi.txt"
          f"{', ' + OUTPUT_BASE + '_order4.txt' if COMPUTE_ORDER4 else ''}, figures in "
          f"{OUTPUT_BASE}.pdf, {OUTPUT_BASE}_bins.pdf, {OUTPUT_BASE}_xi.pdf (and .png)")


if __name__ == '__main__':
    main()
