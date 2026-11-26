# Benchmarks of the extrapolated fields

Two scripts evaluate a time series of extrapolations, one directory per time slice
(`./NNNN/B0.fits`, `./NNNN/Bnlfff.fits`, `./NNNN/Bpot.fits`):

| Script | Evaluates | Outputs |
|---|---|---|
| `compute_B0_forcefree_metrics.py` | input magnetograms (lower boundary) | `B0_forcefree.npz`, `.txt`, `.pdf`, `.png` |
| `compute_B_benchmark.py` | extrapolated fields | `B_metrics.npz`, `B_metrics.txt`, `B_metrics_bins.txt`, `B_metrics_xi.txt`, `B_metrics_order4.txt` and three figures |

Both are configured by constants at the top of the file (time axis, slice indices, file
patterns, region definitions). All quantities are dimensionless.

---

## Contents

1. [Lower-boundary diagnostics](#1-lower-boundary-diagnostics)
2. [Volume diagnostics: analysis regions](#2-volume-diagnostics-analysis-regions)
3. [Current–field alignment: σ_J and σ_J^CW](#3-currentfield-alignment-σ_j-and-σ_jcw)
4. [Solenoidality: f_div](#4-solenoidality-f_div)
5. [Force balance: ξ and ξ_⊥](#5-force-balance-ξ-and-ξ_)
6. [Field-strength categories](#6-field-strength-categories)
7. [Numerical checks](#7-numerical-checks)
8. [Output files and figures](#8-output-files-and-figures)
9. [Interpretation notes](#9-interpretation-notes)
10. [References](#10-references)

---

## 1. Lower-boundary diagnostics

*Script: `compute_B0_forcefree_metrics.py`.*

A force-free field above the plane $z=0$ exerts no net Lorentz force and no net torque on the
volume. With the Maxwell stress tensor this leads to integral constraints on the boundary data
(Aly 1989; Low 1985), used by Metcalf et al. (1995) as a test of the force-freeness of measured
vector magnetograms. With sums over the pixels of the magnetogram and $x, y$ measured from the
centre of the field of view, the script computes (normalisation of Wiegelmann, Inhester &
Sakurai 2006)

```math
f_x=\frac{\sum B_xB_z}{\sum B^2},\qquad
f_y=\frac{\sum B_yB_z}{\sum B^2},\qquad
f_z=\frac{\sum\left(B_x^2+B_y^2-B_z^2\right)}{\sum B^2},
```

```math
\epsilon_{\rm force}=|f_x|+|f_y|+|f_z|,
```

```math
\epsilon_{\rm torque}=\frac{\left|\sum x\,(B_t^2-B_z^2)\right|+\left|\sum y\,(B_t^2-B_z^2)\right|
+\left|\sum\left(y\,B_xB_z-x\,B_yB_z\right)\right|}{\sum\sqrt{x^2+y^2}\,B^2},
```

with $B_t^2=B_x^2+B_y^2$. Both $\epsilon$ vanish for the boundary of a force-free field; values of
order 0.1 and larger indicate data that are clearly not compatible with a force-free field above
them (the reference line in the figure is at 0.1, `REFERENCE_LEVEL`). The signed components
$f_x, f_y, f_z$ are saved to show which component dominates: a dominant negative $f_z$ means
$\sum B_z^2>\sum B_t^2$.

Further quantities:

```math
\epsilon_{\rm flux}=\frac{\sum B_z}{\sum|B_z|},\qquad \Phi=\sum|B_z|\,\Delta^2\ \ [\mathrm{Mx}] .
```

**Remarks.**

* The criteria are *necessary* conditions: local forces in different parts of the field of view
  can cancel in the sums.
* The torque depends on the choice of the origin when the net force does not vanish, so
  $\epsilon_{\rm torque}$ is meaningful only when $\epsilon_{\rm force}$ is small and the flux is balanced.
* Noise in the horizontal field adds a positive bias to $\sum B_t^2$ and thus to $f_z$. With
  `B_MIN` (e.g. 100 G) all quantities are computed a second time from pixels with $|\mathbf B|\ge$
  `B_MIN` only (dashed lines), which shows the influence of the weak, noisy field.

## 2. Volume diagnostics: analysis regions

*Script: `compute_B_benchmark.py`.*

The extrapolations are not meant to be force-free in the buffer layer of the optimisation (where
the weight of the functional decreases to zero) nor in the lowest layers. All volume metrics are
therefore evaluated in

* the **inner region**: $x, y \in [n_d, n-n_d)$ and $z\in[z_{\rm trim}, n_z-n_d)$ grid points
  (`ND` = 40, `TRIM_BOTTOM` = 2);
* the **coronal region**: the same $x, y$ range and $z\ge z_{\rm cor}$ (`Z_CORONA_MM`, default 5 Mm;
  the first layer with height $k\,\Delta\ge z_{\rm cor}$).

Integrals are evaluated with the trapezoidal rule. Derivatives are second-order centred
differences in the interior and one-sided second-order differences at the array edges. The cube is
cropped on reading to the integration region plus a margin of `DERIV_MARGIN` points, which gives
results identical to derivatives computed on the full grid. The region boundaries limit only the
integration, not the computation of the derivatives.

## 3. Current–field alignment: σ_J and σ_J^CW

With $\mathbf J=\nabla\times\mathbf B$ and $\theta$ the angle between $\mathbf J$ and $\mathbf B$,
$\sin\theta=|\mathbf J\times\mathbf B|/(|\mathbf J||\mathbf B|)$:

```math
\sigma_J=\left(\frac{\int|\mathbf J\times\mathbf B|^2/B^2\,dV}{\int J^2\,dV}\right)^{1/2},
\qquad
\sigma_J^{\rm CW}=\frac{\sum_i|\mathbf J_i|\sin\theta_i}{\sum_i|\mathbf J_i|} .
```

$\sigma_J$ is the $J^2$-weighted rms of $\sin\theta$; $\sigma_J^{\rm CW}$ is the current-weighted mean of
$\sin\theta$ introduced by Wheatland et al. (2000) and used in the NLFFF comparisons of Schrijver et
al. (2006) and DeRosa et al. (2015). Both are 0 for a force-free field.

**Reference values.** Both measures depend only on the *direction* of the current, not on its
magnitude. For currents oriented isotropically at random with respect to $\mathbf B$,
$\langle\sin^2\theta\rangle=2/3$ and $\langle\sin\theta\rangle=\pi/4$, so

```math
\sigma_J^{\rm rand}=\sqrt{2/3}\approx0.82,\qquad \sigma_J^{\rm CW,\,rand}=\pi/4\approx0.79 .
```

Values close to these mean that the currents carry no recognisable force-free structure. This
happens typically where the currents are weak (residual or numerical currents in a nearly
potential field), which is why the force-balance measures of Sect. 5 are needed.

## 4. Solenoidality: f_div

Following the fractional flux $f_i=|\nabla\cdot\mathbf B|_i\,\Delta/(6|\mathbf B|_i)$ through the faces of a
grid cell (DeRosa et al. 2015), the $B^2$-weighted rms value is

```math
f_{\rm div}=\frac{\Delta}{6}\left(\frac{\int(\nabla\cdot\mathbf B)^2\,dV}{\int B^2\,dV}\right)^{1/2}.
```

Note that a field projected onto the solenoidal subspace with a given discrete operator has a
very small $f_{\rm div}$ when evaluated with the *same* operator; the fourth-order evaluation
(Sect. 7) gives a more realistic estimate of the divergence at the level of the truncation error.

## 5. Force balance: ξ and ξ_⊥

The Lorentz force is the difference of the magnetic tension and the magnetic pressure gradient,

```math
\mathbf J\times\mathbf B=(\mathbf B\cdot\nabla)\mathbf B-\nabla\!\left(\tfrac12B^2\right),
\qquad \nabla\!\left(\tfrac12B^2\right)\equiv\sum_j B_j\nabla B_j ,
```

and in a force-free field the two terms cancel. Writing the pressure gradient in the product form
on the right makes the identity exact also for discrete derivatives (it is verified numerically
to round-off). The script computes

```math
\xi=\frac{\int|\mathbf J\times\mathbf B|\,dV}{\int\left(|(\mathbf B\cdot\nabla)\mathbf B|+|\nabla(B^2/2)|\right)dV},
\qquad
\xi_\perp=\frac{\int|\mathbf J\times\mathbf B|\,dV}{\int\left(|(\mathbf B\cdot\nabla)\mathbf B|_\perp+|\nabla(B^2/2)|_\perp\right)dV},
```

where $\perp$ denotes the components perpendicular to $\mathbf B$.

* Unlike $\sigma_J$, both account for the magnitude of the currents: a nearly potential field with
  weak, randomly oriented currents has a large $\sigma_J$ but a small $\xi$.
* The components of tension and pressure gradient **along** $\mathbf B$ are identical in any field,
  $\mathbf B\cdot(\mathbf B\cdot\nabla)\mathbf B=\mathbf B\cdot\nabla(B^2/2)$, and always cancel in $\mathbf J\times\mathbf B$.
  Including them in the denominator, as in $\xi$, dilutes the ratio, most strongly where the field
  changes mainly along itself (for example along expanding vertical flux tubes). $\xi_\perp$
  measures the unbalanced force relative to the perpendicular forces that have to balance in a
  force-free field, $0\le\xi\le\xi_\perp\le1$. **$\xi_\perp$ is the recommended measure.**
* **Reference value.** If the perpendicular tension and pressure forces had equal magnitudes and
  independent, uniformly distributed directions in the plane perpendicular to $\mathbf B$, then
  $|\mathbf a-\mathbf b|/(|\mathbf a|+|\mathbf b|)=\sin(\varphi/2)$ with $\varphi$ uniform in $[0,\pi]$, whose mean is
  $2/\pi\approx0.64$. $\xi_\perp=0$ for a force-free field.

## 6. Field-strength categories

To see where the residual forces are, the metrics are also evaluated in three categories of the
field strength. In every height layer $z$ the percentiles $P_{30}(z)$ and $P_{60}(z)$ of $|\mathbf B|$ in
the inner $x, y$ region are computed (`BIN_PERCENTILES`), and the points are classified as

| Category | Condition |
|---|---|
| weak field | $\lvert\mathbf B\rvert<P_{30}(z)$ |
| mid-range field | $P_{30}(z)\le\lvert\mathbf B\rvert<P_{60}(z)$ |
| strong field | $\lvert\mathbf B\rvert\ge P_{60}(z)$ |

Because the percentiles are taken per layer, "strong field" means the strongest 40 % of the field
*at each height* (in the low atmosphere: umbrae, penumbrae and plage; higher up: the loops rooted
there), not a fixed field-strength threshold. $\sigma_J$, $\sigma_J^{\rm CW}$, $\xi$ and $\xi_\perp$ are
evaluated in each category, for the inner and for the coronal region. The categories are the same
for both regions.

## 7. Numerical checks

**Fourth-order derivatives** (`COMPUTE_ORDER4`). All metrics are recomputed with fourth-order
centred differences,

```math
f'_i\approx\frac{f_{i-2}-8f_{i-1}+8f_{i+1}-f_{i+2}}{12\,\Delta},
```

at the same points and with the same categories. The truncation error of the second-order scheme
scales as $\Delta^2$, that of the fourth-order scheme as $\Delta^4$; the relative difference
$(q_{\rm 2nd}-q_{\rm 4th})/q_{\rm 4th}$ estimates the discretisation error of the second-order metrics
(file `B_metrics_order4.txt`, dotted lines in the $\xi$ figure).

**Potential field: round-off check** (`COMPUTE_POTENTIAL`). The same metrics are evaluated for
`Bpot.fits`. This field is the discrete gradient of a scalar potential; centred difference
operators in different directions commute, so its discrete curl vanishes identically. The values
obtained for it therefore measure only round-off (the files are stored in single precision) and
**not** the truncation error of the difference scheme; use the fourth-order comparison for that.
The ratio

```math
\eta=\left(\frac{\int J^2\,dV\ (\texttt{Bnlfff})}{\int J^2\,dV\ (\texttt{Bpot})}\right)^{1/2}
```

at the same points is saved in `B_metrics_xi.txt` for completeness; it is not a signal-to-noise
ratio of the currents.

## 8. Output files and figures

| File | Contents |
|---|---|
| `B_metrics.txt` | $\sigma_J$, $\sigma_J^{\rm CW}$, $f_{\rm div}$ for the inner and coronal regions |
| `B_metrics_bins.txt` | $\sigma_J$, $\sigma_J^{\rm CW}$ in the three categories, inner and coronal |
| `B_metrics_xi.txt` | $\xi$, $\xi_\perp$ (total and per category), the potential-field values and $\eta$ |
| `B_metrics_order4.txt` | pairs of 2nd/4th-order values of all scalar metrics, 4th-order category values |
| `B_metrics.npz` | all arrays (time axis, all sets, categories, settings) |
| `B_metrics.pdf/.png` | $\sigma_J$, $\sigma_J^{\rm CW}$ (left axis) and $f_{\rm div}$ (right axis), inner (dark) and coronal (light) |
| `B_metrics_bins.pdf/.png` | `BIN_METRIC` ($\sigma_J$ or $\sigma_J^{\rm CW}$) in the categories, inner (solid) and coronal (dashed) |
| `B_metrics_xi.pdf/.png` | (a) $\xi$ inner and coronal, 2nd order (solid) and 4th order (dotted), potential-field check (grey); (b) $\xi$ in the categories |
| `B0_forcefree.*` | $\epsilon_{\rm force}$, $\epsilon_{\rm torque}$, $f_x, f_y, f_z$, $\epsilon_{\rm flux}$, $\Phi$ |

Rows of the text files correspond to the requested slice indices; the first two columns are the
index and the normalised time.

## 9. Interpretation notes

* **Use several metrics together.** $\sigma_J$ is sensitive only to the direction of the currents
  and is misleading where the currents are weak; $\xi$ is diluted where field-aligned forces are
  large. $\xi_\perp$ together with $\sigma_J$ and the field-strength categories gives a consistent
  picture.
* **Coronal values of $\sigma_J$ near the random-orientation limit** indicate weak currents without
  force-free structure; whether they carry significant forces is decided by $\xi_\perp$.
* **Relation to the boundary.** If the time evolution of the volume metrics follows that of
  $\epsilon_{\rm force}$ of the input magnetograms, the residual forces originate in the boundary data
  rather than in the optimisation. Correlation of time series alone does not establish causation,
  in particular during flux emergence, when many quantities change together.
* **Discretisation.** Differences of a few per cent between the second- and fourth-order results
  mean that the metrics describe the extrapolated field, not the difference scheme.
* **Energy.** A field that is solenoidal to the accuracy of the grid satisfies $E=E_{\rm pot}+E_J$ and
  Thomson's theorem; residual forces, however, mean that $E-E_{\rm pot}$ contains the energy of
  currents that are not force-free and should be treated as a model-dependent estimate.

## 10. References

* Aly, J. J. 1989, Sol. Phys., 120, 19
* DeRosa, M. L., Wheatland, M. S., Leka, K. D., et al. 2015, ApJ, 811, 107
* Low, B. C. 1985, in Measurements of Solar Vector Magnetic Fields, NASA CP-2374, 49
* Metcalf, T. R., Jiao, L., McClymont, A. N., Canfield, R. C., & Uitenbroek, H. 1995, ApJ, 439, 474
* Schrijver, C. J., DeRosa, M. L., Metcalf, T. R., et al. 2006, Sol. Phys., 235, 161
* Valori, G., Démoulin, P., Pariat, E., & Masson, S. 2013, A&A, 553, A38
* Wheatland, M. S., Sturrock, P. A., & Roumeliotis, G. 2000, ApJ, 540, 1150
* Wiegelmann, T., Inhester, B., & Sakurai, T. 2006, Sol. Phys., 233, 215
