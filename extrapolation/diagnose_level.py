#!/usr/bin/env python3
"""
Diagnostics of an intermediate result of one level (levelK...npz in nlfff_checkpoints).

1. Stiffness of the functional L1 around weak field: q = |J| h / |B| (h = grid step).
   For q >~ 1 the field direction changes by radians within one cell (neighbourhood of
   null points and separatrices). There the second derivative of L1 grows as q^2, which
   limits the stable step length for the whole box.
2. Height profiles of |B|, f_div, sigma_J, sigma_J_CW, the shares of the currents (int |J|^2)
   and of the forces (int |J_perp|^2, i.e. the share of L1), the relative current strength and
   the non-potential energy E_J = int |B - B_pot|^2/(2 mu0) dV: where the currents are, where the
   actual Lorentz forces are and at which heights the free energy resides. The total cross
   term 2 int B_pot.B_J serves as a test of solenoidality.
   The projected field (..._proj.npz) is the most suitable one for the free-energy distribution.

Usage (in the same directory as nlfff_extrapolation.py):
    python diagnose_level.py nlfff_checkpoints/run_.../level4of4_832x832x384_proj.npz
"""
import os
import sys

import numpy as np

import nlfff_extrapolation as N

fname = sys.argv[1]
d = np.load(fname)
B, nd = d['B'], int(d['nd'])
if 'pad' in d and int(d['pad']) > 0:          # padded computational box -> data area
    p = int(d['pad'])
    B = B[:, p:B.shape[1] - p, p:B.shape[2] - p]
    print(f"(cropped padding of {p} points on each side)")
if 'nd_diag' in d:                             # margin of the diagnostics in the cropped cube
    nd = int(d['nd_diag'])
_, nx, ny, nz = B.shape
# grid step as in nlfff_extrapolation.py: step of the finest grid x scale of the level
mg = os.path.join(os.path.dirname(fname), 'magnetogram_clean.npz')
nx_full = int(np.load(mg)['Bm'].shape[1]) if os.path.exists(mg) else nx
dx_km = (N.X_TARGET.max() - N.X_TARGET.min()) / (nx_full - 1) * N.L0_M / 1e3 * (nx_full // nx)
inner = (slice(nd, nx - nd), slice(nd, ny - nd), slice(0, nz - nd))
print(f"{fname}: {nx}x{ny}x{nz}, nd = {nd}, dx = {dx_km:.1f} km")

absB = np.sqrt((B ** 2).sum(axis=0))
J = N.curl(B, 1.0)                            # |J| h in G (index units)
q = np.sqrt((J ** 2).sum(axis=0)) / np.maximum(absB, 1e-30)
Bi, qi = absB[inner], q[inner]

print("\n|B| in the inner region [G]: percentiles 0.01 %, 1 %, 50 %:",
      ", ".join(f"{v:.3g}" for v in np.percentile(Bi, [0.01, 1, 50])), f"  min {Bi.min():.3g}")
for t in (0.1, 1.0, 5.0):
    print(f"  fraction of points with |B| < {t:4.1f} G: {np.mean(Bi < t):.2e}")

print("\nq = |J| h / |B|: percentiles 50 %, 99 %, 99.9 %, 99.99 %, max:",
      ", ".join(f"{v:.3g}" for v in np.percentile(qi, [50, 99, 99.9, 99.99])), f"{qi.max():.3g}")
for t in (0.3, 1.0, 3.0):
    m = qi > t
    if m.any():
        zs = np.nonzero(m)[2]
        print(f"  q > {t}: fraction {m.mean():.2e}, median |B| {np.median(Bi[m]):.3g} G, "
              f"height (layers) median {np.median(zs):.0f}, 90 % below {np.percentile(zs, 90):.0f}")

print("\nPotential field and height profiles ...")
Bp, _ = N.neumann_potential_field(B, keep_bottom=True)
BJ2 = sum((B[a] - Bp[a]).astype(np.float64) ** 2 for a in range(3))    # |B_J|², B_J = B - B_pot
Bp2 = sum(Bp[a].astype(np.float64) ** 2 for a in range(3))
cross = sum(2.0 * Bp[a] * (B[a] - Bp[a]) for a in range(3))
del Bp
div = N.divergence(B, 1.0)
jperp = np.sqrt((N.cross(J, B) ** 2).sum(axis=0)) / np.maximum(absB, 1e-30)
absJ = np.sqrt((J ** 2).sum(axis=0))
xy = (slice(nd, nx - nd), slice(nd, ny - nd))
E_tot = float((absB[inner].astype(np.float64) ** 2).sum())
Ep_tot = float(Bp2[inner].sum())
EJ_tot = float(BJ2[inner].sum())
cross_tot = float(cross[inner].sum())
J2 = absJ.astype(np.float64) ** 2                  # |J|^2 (unit step)
JP2 = jperp.astype(np.float64) ** 2                # |J_perp|^2 = |J x B|^2/B^2 (integrand of L1)
J2_tot = float(J2[inner].sum())
JP2_tot = float(JP2[inner].sum())
to_joule = N.GAUSS ** 2 / (2 * N.MU0) * (dx_km * 1e3) ** 3   # G^2 per cell -> J

bands = sorted(set(np.unique(np.r_[0, 1, 2, 5, np.geomspace(10, nz - nd, 6).astype(int)])))
bands = [b for b in bands if b < nz - nd] + [nz - nd]
print("  columns: sigma_J = sqrt(sum|J_perp|^2/sum|J|^2) (J^2-weighted), sigma_J_CW = sum|J_perp|/sum|J|,")
print("           intJ2, intJp2 = share of the band in sum|J|^2 and sum|J_perp|^2 (intJp2 ~ share of L1),")
print("           |J|h/|B| = <|J|>*step/<|B|>, E = share of the band in the total energy,")
print("           E_J = int |B - B_pot|^2/(2 mu0) dV in the band [J], E_J share = share of the total E_J,")
print("           E_J/E = fraction of non-potential energy in the energy of the band")
print(f"  {'layers z':>11s} {'height [Mm]':>13s} {'<|B|> [G]':>10s} {'f_div':>9s} "
      f"{'sigma_J':>8s} {'sigma_J_CW':>10s} {'intJ2':>6s} {'intJp2':>6s} {'|J|h/|B|':>9s} "
      f"{'E':>6s} {'E_J [J]':>10s} {'E_J share':>9s} {'E_J/E':>7s}")
for z0, z1 in zip(bands[:-1], bands[1:]):
    sl = xy + (slice(z0, z1),)
    b2 = float((absB[sl].astype(np.float64) ** 2).sum())
    fd = np.sqrt(float((div[sl].astype(np.float64) ** 2).sum()) / b2) / 6.0
    j2, jp2 = float(J2[sl].sum()), float(JP2[sl].sum())
    sj = np.sqrt(jp2 / j2) if j2 > 0 else np.nan
    cw = float(jperp[sl].sum()) / float(absJ[sl].sum())
    jrel = float(absJ[sl].mean()) / float(absB[sl].mean())
    ej = float(BJ2[sl].sum())
    print(f"  {z0:5d}–{z1 - 1:<5d} {z0 * dx_km / 1e3:6.2f}–{(z1 - 1) * dx_km / 1e3:<6.2f} "
          f"{float(absB[sl].mean()):10.1f} {fd:9.2e} {sj:8.4f} {cw:10.4f} "
          f"{j2 / J2_tot:6.3f} {jp2 / JP2_tot:6.3f} {jrel:9.2e} {b2 / E_tot:6.3f} "
          f"{ej * to_joule:10.3e} {ej / EJ_tot:9.3f} {ej / b2:7.4f}")

print("\nTotal in the inner region (simple sums over grid nodes):")
print(f"  E = {E_tot * to_joule:.4e} J,  E_pot = {Ep_tot * to_joule:.4e} J,  "
      f"E_J = {EJ_tot * to_joule:.4e} J")
print(f"  E - E_pot = {(E_tot - Ep_tot) * to_joule:+.4e} J,  "
      f"cross term 2 int B_pot.B_J = {cross_tot / E_tot:+.3e} E")
print("  (For a solenoidal field the cross term is ~ 0 and E - E_pot = E_J; otherwise its size")
print("   is a test of solenoidality. E_J is a positive density and can be split by height; the")
print("   difference E - E_pot per layer cannot, because the cross term does not cancel in subvolumes.)")
