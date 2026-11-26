#!/usr/bin/env python3
"""
Non-force-freeness of the input magnetograms B0.fits as a function of time.

For every slice ./NNNN/B0.fits the integral criteria of Aly for the net Lorentz
force and torque on the photospheric boundary are computed (Aly 1989; Metcalf et al.
1995; normalisation following Wiegelmann, Inhester & Sakurai 2006). A force-free field
above the boundary requires both quantities to vanish; values of order 0.1 and larger
indicate that the magnetogram is not compatible with a force-free field.

  ε_force  = ( |Σ Bx Bz| + |Σ By Bz| + |Σ (Bx² + By² − Bz²)| ) / Σ B²

  ε_torque = ( |Σ x (Bx² + By² − Bz²)| + |Σ y (Bx² + By² − Bz²)|
               + |Σ (y Bx Bz − x By Bz)| ) / Σ sqrt(x² + y²) B²

The sums run over the magnetogram pixels; x, y are pixel coordinates relative to the
centre of the field of view (the ratios do not depend on the pixel size). The torque
depends on the choice of the origin if the net force does not vanish.

For context the following quantities are saved as well:
  f_x, f_y, f_z   individual normalised force components with sign
                  (Σ BxBz, Σ ByBz, Σ (Bx² + By² − Bz²)) / Σ B²
  ε_flux          flux imbalance Σ Bz / Σ |Bz|
  Φ               total unsigned flux Σ |Bz| dA  [Mx]

Optionally (B_MIN) everything is computed once more from pixels with |B| ≥ B_MIN only,
to assess the effect of noise in the weak field (noise in the transverse field increases Σ Bt²).

Input format as in nlfff_extrapolation.py: FITS with three components
(Bx, By, Bz) in G, shape (3, NY, NX) or (NY, NX, 3), slices in image convention [y, x].
"""

import time

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
T_TARGET = np.arange(300) / 100 - 1.0               # time axis
REQUESTED_INDICES = list(range(50, 250))            # slices (directories NNNN)
FILE_PATTERN = './{idx:04d}/B0.fits'                # input magnetogram of a slice
IMAGE_CONVENTION = True                             # slices stored as [y, x]
PIXEL_KM = 70e3 / 256                               # pixel size [km] (for the flux Φ)
B_MIN = None                                        # e.g. 100.0 [G]: second set from |B| ≥ B_MIN only
REFERENCE_LEVEL = 0.1                               # indicative limit of compatibility with a force-free field
OUTPUT_BASE = 'B0_forcefree'                        # creates .npz, .txt, .pdf, .png


# ---------------------------------------------------------------------------
# Reading and metrics
# ---------------------------------------------------------------------------
def load_magnetogram(filename):
    """Return (Bx, By, Bz), each as an array [ix, iy] in G."""
    with fits.open(filename) as hdul:
        data = np.array(hdul[0].data, dtype=np.float64)
    if data.ndim != 3 or 3 not in (data.shape[0], data.shape[-1]):
        raise ValueError(f"{filename}: expected an array with 3 components, shape {data.shape}")
    if data.shape[0] != 3:
        data = np.moveaxis(data, -1, 0)
    if IMAGE_CONVENTION:
        data = np.transpose(data, (0, 2, 1))
    return data[0], data[1], data[2]


def forcefree_metrics(Bx, By, Bz, mask=None):
    """ε_force, ε_torque, (f_x, f_y, f_z), ε_flux, Φ [Mx] for the pixels in the mask."""
    nx, ny = Bz.shape
    x = (np.arange(nx) - (nx - 1) / 2.0)[:, None] * np.ones((1, ny))
    y = (np.arange(ny) - (ny - 1) / 2.0)[None, :] * np.ones((nx, 1))
    if mask is not None:
        Bx, By, Bz, x, y = Bx[mask], By[mask], Bz[mask], x[mask], y[mask]
    B2 = Bx * Bx + By * By + Bz * Bz
    Bt2_Bz2 = Bx * Bx + By * By - Bz * Bz
    norm_f = B2.sum()
    norm_t = (np.sqrt(x * x + y * y) * B2).sum()

    fx = (Bx * Bz).sum() / norm_f
    fy = (By * Bz).sum() / norm_f
    fz = Bt2_Bz2.sum() / norm_f
    eps_force = abs(fx) + abs(fy) + abs(fz)
    eps_torque = (abs((x * Bt2_Bz2).sum()) + abs((y * Bt2_Bz2).sum())
                  + abs((y * Bx * Bz - x * By * Bz).sum())) / norm_t

    abs_flux = np.abs(Bz).sum()
    eps_flux = Bz.sum() / abs_flux
    dA_cm2 = (PIXEL_KM * 1e5) ** 2
    return dict(eps_force=eps_force, eps_torque=eps_torque, fx=fx, fy=fy, fz=fz,
                eps_flux=eps_flux, flux_Mx=abs_flux * dA_cm2)


QUANTITIES = ('eps_force', 'eps_torque', 'fx', 'fy', 'fz', 'eps_flux', 'flux_Mx')


# ---------------------------------------------------------------------------
# Saving and plotting
# ---------------------------------------------------------------------------
def save_results(res, done, sets):
    idx = np.asarray(REQUESTED_INDICES)
    out = dict(T_target=T_TARGET, requested_indices=idx, computed_mask=done,
               b_min=np.nan if B_MIN is None else B_MIN)
    cols, names = [idx, T_TARGET[idx]], ['index', 'T_target']
    for s in sets:
        suf = '' if s == 'all' else '_bmin'
        for q in QUANTITIES:
            out[q + suf] = res[s][q]
            cols.append(res[s][q][idx])
            names.append(q + suf)
    np.savez(OUTPUT_BASE + '.npz', **out)
    header = ('  '.join(names) + '\n'
              'eps_force  = (|sum BxBz| + |sum ByBz| + |sum(Bx^2+By^2-Bz^2)|) / sum B^2\n'
              'eps_torque = (|sum x(Bt^2-Bz^2)| + |sum y(Bt^2-Bz^2)| + |sum(yBxBz-xByBz)|)'
              ' / sum r B^2   (x, y from the centre of the field of view)\n'
              'fx, fy, fz = sum BxBz, sum ByBz, sum(Bt^2-Bz^2), all / sum B^2;  '
              'eps_flux = sum Bz / sum |Bz|;  flux_Mx = sum |Bz| dA'
              + ('' if B_MIN is None else f'\n_bmin: only pixels with |B| >= {B_MIN} G'))
    np.savetxt(OUTPUT_BASE + '.txt', np.column_stack(cols), header=header,
               fmt=['%5d', '%8.2f'] + ['%.6e'] * (len(cols) - 2))


def plot_results(res, done, sets):
    t = T_TARGET[done]
    plt.rcParams["axes.formatter.use_mathtext"] = True
    plt.rcParams.update({'font.size': 16})
    fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(11, 9), sharex=True,
                                   gridspec_kw={'height_ratios': [2, 1]})

    styles = {'all': ('-', 'all pixels'),
              'bmin': ('--', f'|B| ≥ {B_MIN:g} G' if B_MIN is not None else '')}
    handles = []
    for s in sets:
        ls, lab = styles[s]
        handles.append(ax1.plot(t, res[s]['eps_force'][done], color='tab:blue', linestyle=ls,
                                linewidth=2.0, label=r'$\epsilon_{\rm force}$, ' + lab)[0])
        handles.append(ax1.plot(t, res[s]['eps_torque'][done], color='tab:red', linestyle=ls,
                                linewidth=2.0, label=r'$\epsilon_{\rm torque}$, ' + lab)[0])
    if REFERENCE_LEVEL is not None:
        handles.append(ax1.axhline(REFERENCE_LEVEL, color='gray', linestyle=':', linewidth=1.5,
                                   label=f'reference level {REFERENCE_LEVEL:g}'))
    ax1.set_ylabel('non-force-free metric')
    ax1.set_ylim(bottom=0)
    ax1.grid(alpha=0.3)
    ax1.legend(handles=handles, loc='best', fontsize=12)
    ax1.set_title('Net Lorentz force and torque of input magnetograms', fontsize=15)

    s0 = sets[0]
    l3, = ax3.plot(t, 100 * res[s0]['eps_flux'][done], color='tab:green', linewidth=2.0,
                   label=r'flux imbalance $\Sigma B_z / \Sigma |B_z|$')
    ax3.axhline(0, color='gray', linewidth=0.8)
    ax3.set_ylabel('imbalance [%]', color='tab:green')
    ax3.tick_params(axis='y', labelcolor='tab:green')
    ax4 = ax3.twinx()
    l4, = ax4.plot(t, res[s0]['flux_Mx'][done], color='tab:purple', linewidth=2.0, linestyle='--',
                   label=r'unsigned flux $\Phi$')
    ax4.set_ylabel(r'$\Phi$ [Mx]', color='tab:purple')
    ax4.tick_params(axis='y', labelcolor='tab:purple')
    ax3.legend(handles=[l3, l4], loc='best', fontsize=12)
    ax3.set_xlabel('T [normalised]')
    ax3.grid(alpha=0.3)
    if t.size:
        ax3.set_xlim(t.min(), t.max())

    fig.tight_layout()
    fig.savefig(OUTPUT_BASE + '.pdf', format='PDF')
    fig.savefig(OUTPUT_BASE + '.png', format='PNG', dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    sets = ['all'] + ([] if B_MIN is None else ['bmin'])
    res = {s: {q: np.full(T_TARGET.shape, np.nan) for q in QUANTITIES} for s in sets}
    done = np.zeros(T_TARGET.shape, dtype=bool)

    for idx in REQUESTED_INDICES:
        filename = FILE_PATTERN.format(idx=idx)
        t0 = time.time()
        try:
            Bx, By, Bz = load_magnetogram(filename)
        except FileNotFoundError:
            print(f"[{idx:4d}] File {filename} not found, skipping.")
            continue
        bad = ~(np.isfinite(Bx) & np.isfinite(By) & np.isfinite(Bz))
        if bad.any():
            print(f"   WARNING: {int(bad.sum())} NaN/inf pixels, excluded.")
        good = ~bad
        masks = {'all': good}
        if B_MIN is not None:
            masks['bmin'] = good & (np.sqrt(Bx ** 2 + By ** 2 + Bz ** 2) >= B_MIN)
        msg = f"[{idx:4d}] T = {T_TARGET[idx]:+.2f}"
        for s in sets:
            if not masks[s].any():
                print(f"   WARNING: no pixels for set {s}.")
                continue
            m = forcefree_metrics(Bx, By, Bz, masks[s])
            for q in QUANTITIES:
                res[s][q][idx] = m[q]
            msg += (f"  {'' if s == 'all' else f'|B|≥{B_MIN:g} G: '}eps_force = {m['eps_force']:.4f}"
                    f"  eps_torque = {m['eps_torque']:.4f}")
            if s == 'all':
                msg += f"  flux imbalance = {100 * m['eps_flux']:+.2f} %"
        done[idx] = True
        print(msg + f"  ({time.time() - t0:.1f} s)")

    save_results(res, done, sets)
    plot_results(res, done, sets)
    print(f"Done: {int(done.sum())}/{len(REQUESTED_INDICES)} magnetograms, "
          f"results in {OUTPUT_BASE}.npz/.txt, plot in {OUTPUT_BASE}.pdf/.png")


if __name__ == '__main__':
    main()
