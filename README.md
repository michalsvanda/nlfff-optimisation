# nlfff-optimisation

Nonlinear force-free field (NLFFF) extrapolation of photospheric vector magnetograms by the
optimisation method, together with a set of benchmarks for the force-freeness and
solenoidality of the extrapolated fields.

The code is a Python reimplementation of the optimisation approach of
Wheatland, Sturrock & Roumeliotis (2000) in the form developed by Wiegelmann (2004) and
Wiegelmann et al. (2012), with several modifications of the functional, of the treatment of the
lower boundary and of the numerics. It was developed for the extrapolation of a time series of
ensemble-averaged vector magnetograms of a bipolar active region (Švanda et al. 2025 and the
follow-up study), but in principle it can be applied to any vector magnetogram on a uniform grid, 
yet, it might require some tweaking in terms of the grids, units etc. 

Disclaimer: The code comes with no warranty, it is provided "as is", it may contain errors. Use of
the code is at your sole risk. The code is provided under the GPL license. 

| Directory | Contents |
|---|---|
| [`extrapolation/`](extrapolation) | `nlfff_extrapolation.py` (the extrapolation), `config.ini` (all parameters), `diagnose_level.py` (height profiles of a result) |
| [`benchmarks/`](benchmarks) | `compute_B_benchmark.py` (metrics of the extrapolated fields), `compute_B0_forcefree_metrics.py` (metrics of the input magnetograms); detailed description in [`benchmarks/README.md`](benchmarks/README.md) |

---

## Contents

1. [Requirements](#requirements)
2. [Quick start](#quick-start)
3. [Input and output formats](#input-and-output-formats)
4. [Method](#method)
   1. [Force-free field and the optimisation approach](#41-force-free-field-and-the-optimisation-approach)
   2. [The functional](#42-the-functional)
   3. [Discretisation and the exact gradient](#43-discretisation-and-the-exact-gradient)
   4. [Iteration](#44-iteration)
   5. [Multigrid](#45-multigrid)
   6. [Lower boundary: padding instead of preprocessing](#46-lower-boundary-padding-instead-of-preprocessing)
   7. [Solenoidal projection](#47-solenoidal-projection)
   8. [Potential field and magnetic energies](#48-potential-field-and-magnetic-energies)
   9. [Differences from the reference implementation](#49-differences-from-the-reference-implementation)
5. [Configuration reference](#configuration-reference)
6. [Diagnostics written to the log](#diagnostics-written-to-the-log)
7. [Checkpoints and resuming](#checkpoints-and-resuming)
8. [Performance](#performance)
9. [Benchmarks](#benchmarks)
10. [References](#references)
11. [Licence](#licence)

---

## Requirements

* Python ≥ 3.9
* `numpy`, `scipy`, `astropy`
* `numba` (strongly recommended; without it a single-threaded NumPy reference backend is used)
* `matplotlib` (benchmarks only)

```bash
pip install -r requirements.txt
```

## Quick start

```bash
mkdir run && cd run
cp /path/to/B0.fits .                       # vector magnetogram, see below
cp ../extrapolation/config.ini .            # edit if needed
python ../extrapolation/nlfff_extrapolation.py            # or: ... my_config.ini
```

The script writes `Bnlfff.fits` (extrapolated field), `Bpot.fits` (its potential field),
`log.txt` (progress, quality metrics and energies) and a checkpoint directory
`nlfff_checkpoints/run_YYYYMMDD_HHMMSS/` with the results of all multigrid levels.
For a quick test set `[grid] stop_after_level = 2`.

Height profiles of the currents, forces and free energy of a result:

```bash
python ../extrapolation/diagnose_level.py nlfff_checkpoints/run_.../level4of4_832x832x384_proj.npz
```

## Input and output formats

**Input** (`[files] input`, default `B0.fits`): vector magnetogram in gauss with the three
components $B_x, B_y, B_z$ (local Cartesian, $z$ vertical), as an array of shape `(3, NY, NX)` or
`(NY, NX, 3)` in NumPy order. With `image_convention = true` the 2D slices are stored as
`[y, x]` (this is the FITS or IDL convention). The pixel size is taken from `[physics] l0_m`: one normalised length unit equals
`l0_m` metres and the horizontal axis spans 3 units over 768 pixels, i.e. the grid step is
$\Delta = l_0/256$ (273.4 km for $l_0 = 70$ Mm). For data with a different pixel size, change
`X_TARGET` and `l0_m` accordingly.

**Output** (`Bnlfff.fits`, `Bpot.fits`): array of shape `(3, Y, X, Z)` in NumPy order,
components in the order $(B_y, B_x, B_z)$ stored in gauss. This is the format of the plotting tools used in the project; the order and sign
are documented in the FITS header and in the docstring of `write_cube`. The cubes are cropped
to the horizontal size of the input magnetogram.

## Method

### 4.1 Force-free field and the optimisation approach

In the low-$\beta$ corona the magnetic field is, to a good approximation, force-free:

```math
\mathbf J\times\mathbf B = 0,\qquad \nabla\cdot\mathbf B = 0,\qquad \mathbf J = \nabla\times\mathbf B ,
```

(with $\mu_0$ absorbed into $\mathbf J$). Wheatland, Sturrock & Roumeliotis (2000) proposed to
find such a field in a box above a magnetogram by minimising a functional that vanishes for a
force-free and solenoidal field. The functional is decreased by moving the field along its
(negative) functional derivative. Wiegelmann (2004) introduced a weighting function that
decreases towards the lateral and top boundaries, where the boundary values are not known, and
the method has been developed further for SDO/HMI data (Wiegelmann et al. 2012); see Wiegelmann
& Sakurai (2021) for a review.

### 4.2 The functional

The code minimises the discrete functional

```math
L = \underbrace{h^3\sum_{i\in V} w_i\,g(z_i)\,\frac{|\mathbf J_i\times\mathbf B_i|^2}{B_i^2}}_{L_1}
\;+\;\lambda_2\,\underbrace{h^3\sum_{i\in V} w_i\,(\nabla\cdot\mathbf B)_i^2}_{L_2/\lambda_2}
\;+\;\frac{\lambda_3}{n_{\rm ave}}\underbrace{\sum_{i\in S} m_i\,\big|\mathbf B_i-\mathbf B_i^{\rm obs}\big|^2}_{\text{bottom layer}} .
```

* **Units.** Lengths are measured in units of the horizontal size of the physical domain:
  $n_{\rm ave}=\sqrt{(n_x-2n_d-1)(n_y-2n_d-1)}$ and the grid step is $h=1/n_{\rm ave}$. The field is
  normalised by the mean field strength on the lower boundary of the physical domain. The
  values of $\lambda_2$ and $\lambda_3$ refer to these units.
* **$L_1$ (force-freeness).** $|\mathbf J\times\mathbf B|^2/B^2 = J_\perp^2 B^2/B^2$ penalises the current
  component perpendicular to the field.
* **$L_2$ (solenoidality)** with weight $\lambda_2$ (`[functional] l2_weight`, default in
  `config.ini`: 30).
* **Bottom term** with weight $\lambda_3$ (`l3_weight`, 1). $B_z$ at $z=0$ is fixed to the
  observations, so only the horizontal components contribute.
* **Buffer weight $w$.** $w = p_x(x)\,p_y(y)\,p_z(z)$ is 1 in the physical domain and decreases in a
  buffer layer of $n_d$ points (`[grid] nd`, 40 on the finest grid) at the lateral and top
  boundaries with a cosine profile,
  $p(d) = \tfrac12\left[1+\cos\left(\pi\,d/(n_d-1)\right)\right]$, $d = 0,\dots,n_d-1$ counted from the
  inner edge of the buffer (Wiegelmann 2004). The side and top faces are kept at the initial
  potential field.
* **Height weight $g(z)$** of the force-free term. The photosphere and the
  low chromosphere are not force-free (plasma $\beta\sim1$) and the measured photospheric field is
  in general not compatible with a force-free field above it (Metcalf et al. 1995). The reduced
  weight lets the Lorentz forces required by the boundary data reside in this layer instead of
  removing them by modifying the data (preprocessing), whereas $\nabla\cdot\mathbf B=0$ and the
  data term keep their full weight everywhere. Setting `l1_layer_mm = 0` restores the standard
  functional. Two parameters describe the transition $g_0$ = `l1_layer_bottom` (0.1) and $z_L$ = `l1_layer_mm` (2 Mm),
  following the definition of the weight $g(z)$,

```math
g(z)=\begin{cases} g_0+(1-g_0)\,\tfrac12\left[1-\cos\left(\pi z/z_L\right)\right], & z\lt z_L,\\ 1, & z\ge z_L,\end{cases}
```

  
* **Mask $m$.** $m=1$ in the observed field of view and $m=0$ in the padding
  (Sect. [4.6](#46-lower-boundary-padding-instead-of-preprocessing)). The option
  `mask = transverse` uses $m = |\mathbf B_t|/\max|\mathbf B_t|$ in the data instead.
  
**Why $\lambda_2>1$.** $L_1$ and $L_2$ are both homogeneous of degree 2 in $\mathbf B$. Weakening
the field by a factor $(1-\varepsilon)$ in a sub-volume $V'$ decreases $L_1$ in first order,
$\delta L_1\approx-2\varepsilon L_1(V')$, while the divergence needed at the boundary of $V'$
(with the normal field fixed on the box boundary) is penalised only in second order,
$\delta L_2\propto\lambda_2\varepsilon^2$. The optimum is at $\varepsilon^\ast\propto L_1(V')/\lambda_2>0$:
for a weak divergence penalty the optimiser reduces the forces by weakening the field through a
non-solenoidal component, which shows up as a magnetic energy *below* that of the potential
field. A solenoidal field with the same normal boundary component cannot have $E<E_{\rm pot}$
(Thomson's theorem), so such solutions are artefacts. A larger $\lambda_2$ suppresses the effect;
the remaining divergence is removed by the final projection (Sect. [4.7](#47-solenoidal-projection)).

### 4.3 Discretisation and the exact gradient

Derivatives are second-order centred differences in the interior and one-sided second-order
differences at the edges. Denoting the discrete curl and divergence by $\mathsf C$ and
$\mathsf D$, $\mathbf J=\mathsf C\mathbf B$, $\boldsymbol\Omega = (\mathbf J\times\mathbf B)/B^2$ and
$\tilde w = w\,g(z)$, the exact gradient of the discrete functional is

```math
\mathbf F \equiv -\frac{1}{2h^3}\frac{\partial L}{\partial\mathbf B}
= \tilde w\left(|\boldsymbol\Omega|^2\mathbf B-\boldsymbol\Omega\times\mathbf J\right)
+ \mathsf C^{\mathsf T}\!\left(\tilde w\,\boldsymbol\Omega\times\mathbf B\right)
- \lambda_2\,\mathsf D^{\mathsf T}\!\left(w\,\mathsf D\mathbf B\right)
- \frac{\lambda_3}{h^3 n_{\rm ave}}\,m\,\big(\mathbf B-\mathbf B^{\rm obs}\big)\Big|_{z=0},
```

where $\mathsf C^{\mathsf T}$ and $\mathsf D^{\mathsf T}$ are the transposes of the difference operators,
including the one-sided stencils at the boundaries (in the interior $\mathsf C^{\mathsf T}=\mathsf C$ and
$\mathsf D^{\mathsf T} = -\nabla$). Because the transposes act on the weighted quantities, all terms
containing $\nabla w$ and $\nabla g$ are included automatically. 

The free variables are the interior grid points and the horizontal components of the bottom
layer. $B_z$ at $z=0$ is fixed to the magnetogram and the side and top faces keep the initial
field.

### 4.4 Iteration

Steepest descent with an adaptive step $\mu$:

```math
\mathbf B^{k+1} = \mathbf B^{k} + \mu\,\mathbf F(\mathbf B^{k}) .
```

The initial step is $\mu = 0.1 h^2$. After an accepted step ($L$ decreased) $\mu$ is multiplied
by 1.01; after a rejected step the previous state is restored and $\mu$ is halved. The restored
state is accepted without a new comparison, so that round-off noise in $L$ cannot lead to
repeated rejections. Every `diag_step` iterations (10) the relative change
$|L-L_{\rm prev}|/L$ is evaluated; the level ends when it stays below $10^{-4}$ in 10 consecutive
checks, when $\mu<10^{-7}h^2$, or after `maxit` iterations.

Two backends implement the same formulae: `numba` (default) evaluates $L$ and $\mathbf F$ point by
point in two passes over the grid in parallel; sums over planes are added in a fixed order, so
the results do not depend on the number of threads. `numpy` is a single-threaded reference
implementation.

### 4.5 Multigrid

The computation proceeds over `[grid] levels` (4) levels, each doubling the resolution. The
magnetogram of a coarser level is obtained by averaging over $2\times2$ pixels; $n_d$ and the
padding are scaled accordingly.

* **Initial field of the coarsest level:** the potential field computed from $B_z$ with the
  Green's function of the Neumann problem for the half-space (Sakurai 1982), which provides the
  normal components on the side and top faces. It is then converted, by solving a Neumann
  problem in the box (Sect. [4.8](#48-potential-field-and-magnetic-energies)), into a potential
  field whose $B_z$ at $z=0$ equals the magnetogram exactly and whose net flux through the closed
  boundary vanishes; otherwise the fixed side and top faces would carry flux incompatible with
  the bottom and $\nabla\cdot\mathbf B=0$ could not be satisfied.
* **Finer levels:** the solution is interpolated linearly onto the doubled grid, the bottom layer
  is replaced by the magnetogram of the level and the normal component on the side and top faces
  is corrected uniformly so that the net flux through the closed boundary vanishes.

### 4.6 Lower boundary

Two approaches are implemented to deal with the lower-boundary magnetogram. 

The traditional way is to modify the data: rescaling $B_z$ to zero net flux,
and the preprocessing of Wiegelmann, Inhester & Sakurai (2006), which minimises Aly's integrals
of the net force and torque together with a smoothing term. Both are available
(`[magnetogram] flux_balance`, `preprocess`). 

As a second option, the extrapolation keeps the input magnetogram intact. There is a possibility that the
photospheric field is not force-free and the field of view of an active-region magnetogram is not flux-balanced. 
Then typically the code fails to minimise solenoidal and force-free terms satisfactorily and the resulting extrapolated
field either violates the assumptions or it departs from the lower-boundary magnetogram. To mitigate this issue 
the code offers to embed the magnetogram in a margin of $P$ pixels (`[magnetogram] padding`, 32) on each side.
With $d$ the distance from the data rectangle and $\Pi(\mathbf x)$ the nearest edge pixel of the data,

```math
\mathbf B_{\rm pad}(\mathbf x)=\mathbf B_{\rm obs}\big(\Pi(\mathbf x)\big)\,T(d),\qquad
T(d)=\begin{cases}\tfrac12\left[1+\cos(\pi d/P)\right], & d \lt P,\\ 0, & d\ge P,\end{cases}
```

```math
B_{z,\rm pad}\;\to\;B_{z,\rm pad}+c\,\sin^2(\pi d/P),\qquad
c=-\frac{\sum B_{z,\rm pad}}{\sum\sin^2(\pi d/P)} .
```

The field joins the data continuously, decays to zero at the outer edge, and the compensating
ring makes the net flux of the whole lower boundary zero. The observed data are not changed, and
$m=0$ in the margin, so the horizontal field there is free. The buffer layer of the weight $w$
lies mostly in the padding. All results are cropped back to the size of the data.

### 4.7 Solenoidal projection

The optimisation may end up with a solution in which $\nabla\cdot\mathbf B$ is not zero to the machine precission. 
The result may therefore projected onto the solenoidal subspace with the normal boundary component preserved
(Helmholtz–Hodge decomposition):

```math
\mathbf B_s=\mathbf B-\nabla\psi,\qquad \nabla^2\psi=\nabla\cdot\mathbf B\ \ \text{in } V,\qquad
\frac{\partial\psi}{\partial n}=0\ \ \text{on } \partial V .
```

The Poisson problem is solved directly by a type-I discrete cosine transform (DCT-I) of the
7-point Laplacian. $\mathbf B_s$ is the solenoidal field closest to $\mathbf B$ in the $L^2$ norm among
all fields with the same normal boundary component; it has the same potential field, and
Thomson's theorem $E(\mathbf B_s)\ge E_{\rm pot}$ holds. The projection changes the horizontal field at
$z=0$ by a few Gauss on average and leaves $B_z$ unchanged. The residual divergence is at the
discretisation level ($f_{\rm div}\sim10^{-6}$–$10^{-5}$).

`[projection] mode`:

| Mode | Behaviour |
|---|---|
| `off` | no projection |
| `diagnose` | projection after every level is computed and evaluated; the next level and the output use the raw field |
| `apply` | every level continues from the projected field |
| `final` (recommended) | optimisation as with `off`; projection of the final result only; `Bnlfff.fits` is the projected field and `Bpot.fits` its potential field |

The projection is computed on the full (padded) box and the result is cropped; the potential field
is then recomputed for the cropped cube.

### 4.8 Potential field and magnetic energies

The potential field of a cube is $\mathbf B_p=\nabla\phi$ with

```math
\nabla^2\phi=0\ \ \text{in } V,\qquad \frac{\partial\phi}{\partial n}=\mathbf B\cdot\mathbf n\ \ \text{on all six faces},
```

solved with DCT-I as above. The small residual net flux through the closed boundary (non-zero for
a field with residual divergence or after cropping) is subtracted uniformly from the normal
components on the side and top faces, so that $B_z$ at $z=0$ is preserved exactly; its relative
size is stored in the FITS header (`FLUXIMB`).

With $\mathbf B_J=\mathbf B-\mathbf B_p$,

```math
E=\frac{1}{2\mu_0}\int_V B^2\,dV = E_{\rm pot}+E_J+\frac{1}{\mu_0}\int_V\mathbf B_p\cdot\mathbf B_J\,dV,
\qquad
\int_V\mathbf B_p\cdot\mathbf B_J\,dV = -\int_V\phi\,\nabla\cdot\mathbf B\,dV ,
```

because $\mathbf B_J\cdot\mathbf n=0$ on the boundary and $\nabla\cdot\mathbf B_p=0$. The cross term therefore
measures the residual divergence, and for a solenoidal field $E-E_{\rm pot}=E_J\ge0$
(Thomson's theorem; Valori et al. 2013). The cross term vanishes only for the whole volume: in a
sub-volume (e.g. a height layer) $B^2-B_p^2$ can be negative even for a solenoidal field, so the
height distribution of the free energy should be described by the positive density
$|\mathbf B-\mathbf B_p|^2/2\mu_0$.

### 4.9 Differences from the reference implementation

This code stems from the C implementation of the optimisation code by Thomas Wiegelmann that served as the 
starting point, this code differs in the following:

1. **Exact gradient** of the discrete functional (Sect. 4.3), including the boundary stencils and
   the terms with the gradient of the weight function. In the copy of the C code available to us
   these terms were zero in one routine and had the opposite sign in another, and the step
   direction differed from the gradient of the discrete $L$ near the boundaries.
2. **Handling of rejected steps**: the restored state is always accepted and the sums are
   deterministic, which might lead to the premature termination of the optimisation observed with the
   original code.
3. **Functional**: height-dependent weight of $L_1$ and a by-default larger weight of $L_2$ (Sect. 4.2).
4. **Lower boundary**: additionally to the traditional preprocessing and flux rescaling, padding with a compensating flux ring 
   is offered, which does not modify the observational data (Sect. 4.6).
5. **Initial field**: Green's-function potential field converted into a potential field with
   zero net boundary flux (Sect. 4.5).
6. **Solenoidal projection** of the result and a potential field consistent with all six faces of
   the output cube (Sects. 4.7, 4.8).

## Configuration reference

All parameters are read from `config.ini` (see the comments in the file). Missing entries take
the default values defined at the top of `nlfff_extrapolation.py`.

| Section | Key | `config.ini` | Meaning |
|---|---|---|---|
| `files` | `input`, `output`, `potential`, `log` | `B0.fits`, `Bnlfff.fits`, `Bpot.fits`, `log.txt` | file names |
| | `image_convention` | `true` | input slices stored as `[y, x]` |
| | `output_dtype` | `float32` | precision of the output FITS |
| `grid` | `nz` | 384 | number of layers above the magnetogram |
| | `nd` | 40 | buffer layer at sides and top (finest level) |
| | `levels` | 4 | multigrid levels; sizes and padding must be divisible by $2^{\rm levels-1}$ |
| | `maxit` | 10000 | max. iterations per level |
| | `stop_after_level` | (empty) | stop after the given level (tests) |
| `functional` | `l2_weight` | 30 | $\lambda_2$ |
| | `l3_weight` | 1 | $\lambda_3$ |
| | `mask` | `ones` | `ones` or `transverse` |
| | `l1_layer_mm`, `l1_layer_bottom` | 2.0, 0.1 | $z_L$ [Mm] and $g_0$ of $g(z)$ |
| `magnetogram` | `padding` | 32 | padding $P$ on each side (finest grid) |
| | `flux_balance`, `preprocess` | `false` | data-modifying options |
| | `prepro_mu`, `prepro_maxit` | | parameters of the preprocessing |
| `projection` | `mode` | `final` | `off`, `diagnose`, `apply`, `final` |
| `computation` | `backend`, `threads` | `numba`, 32 | backend and number of threads |
| | `work_dtype`, `diag_step` | `float32`, 10 | NumPy backend precision, diagnostics interval |
| `checkpoints` | `directory`, `interval_s`, `keep`, `resume` | | see [Checkpoints](#checkpoints-and-resuming) |
| `diagnostics` | `trim_bottom`, `margin` | 2, 40 | layers and margin excluded from the metrics |
| `physics` | `l0_m` | 7e7 | normalised length unit in metres |

## Diagnostics written to the log

After every level (and after the projection) the log contains, for the cube cropped to the data
area and an inner region excluding `margin` points at the sides and top and `trim_bottom` layers
at the bottom:

* the metrics $\sigma_J$, $\sigma_J^{\rm CW}$ and $f_{\rm div}$ (definitions in
  [`benchmarks/README.md`](benchmarks/README.md)) in total and for $|\mathbf B|$ in the ranges
  0–100 G, 100–500 G and > 500 G, also separately above the transition layer $z\ge z_L$;
* the magnetic energy, the potential energy, $E_J$ and the cross term for the full box, the inner
  region, and the inner region below and above $z_L$;
* the comparison of the bottom layer with the magnetogram (rms change of the horizontal field,
  relative change and change of azimuth, by $|\mathbf B|$ range);
* the parts $L_1$, $L_2$, $L_3$ of the functional and a summary table over all levels.

`diagnose_level.py` prints height profiles of $|\mathbf B|$, $f_{\rm div}$, $\sigma_J$, $\sigma_J^{\rm CW}$, the
shares of $\int J^2$ and $\int J_\perp^2$, the relative current strength $|\mathbf J|h/|\mathbf B|$ and the
non-potential energy $E_J$, and the stiffness indicator $q=|\mathbf J|h/|\mathbf B|$ that limits the step
size near null points.

## Checkpoints and resuming

Every run writes into its own directory `nlfff_checkpoints/run_YYYYMMDD_HHMMSS/`:

| File | Contents |
|---|---|
| `magnetogram_clean.npz` | magnetogram after the optional cleaning, and its padded version |
| `level{k}of{N}_{nx}x{ny}x{nz}.npz` | result of level $k$ on the full (padded) box |
| `level{k}of{N}_..._proj.npz` | projected result (depending on `mode`) |
| `level{k}of{N}_....fits` | the same, cropped, in the output format |
| `level{k}of{N}_..._it{NNNNNN}.npz` | intermediate state within a level (every `interval_s` seconds) |

Files are written atomically. To resume an interrupted run, set `[checkpoints] resume` to the run
directory and start the script again; the log is appended.

## Performance

On the finest level of a $832\times832\times384$ box (768×768 magnetogram with 32 pixels of padding)
the computation takes 4–5 hours with 32 threads (2600–5700 iterations on the finest level). The
optimiser holds five full vector fields in double precision (about 6.4 GB each), and the
diagnostics and the projection need additional memory; plan for about 64 GB. The first run
compiles the Numba kernels (tens of seconds) and caches them.

## Benchmarks

The directory [`benchmarks/`](benchmarks) contains two scripts for time series of extrapolations:

* `compute_B0_forcefree_metrics.py`: Aly's integral criteria of the net Lorentz force and torque of
  the input magnetograms, flux imbalance and unsigned flux;
* `compute_B_benchmark.py`: $\sigma_J$, $\sigma_J^{\rm CW}$, $f_{\rm div}$ and the force-balance measures
  $\xi$ and $\xi_\perp$ of the extrapolated fields, for the whole volume and for coronal heights, in
  field-strength categories defined by percentiles at every height, with a fourth-order
  discretisation check.

All definitions, their interpretation and reference values are given in
[`benchmarks/README.md`](benchmarks/README.md).

## References

* Aly, J. J. 1989, Sol. Phys., 120, 19
* DeRosa, M. L., Wheatland, M. S., Leka, K. D., et al. 2015, ApJ, 811, 107
* Metcalf, T. R., Jiao, L., McClymont, A. N., Canfield, R. C., & Uitenbroek, H. 1995, ApJ, 439, 474
* Sakurai, T. 1982, Sol. Phys., 76, 301
* Schrijver, C. J., DeRosa, M. L., Metcalf, T. R., et al. 2006, Sol. Phys., 235, 161
* Švanda, M., et al. 2025, A&A, 700, A40
* Valori, G., Démoulin, P., Pariat, E., & Masson, S. 2013, A&A, 553, A38
* Wheatland, M. S., Sturrock, P. A., & Roumeliotis, G. 2000, ApJ, 540, 1150
* Wiegelmann, T. 2004, Sol. Phys., 219, 87
* Wiegelmann, T., Inhester, B., & Sakurai, T. 2006, Sol. Phys., 233, 215
* Wiegelmann, T., & Inhester, B. 2010, A&A, 516, A107
* Wiegelmann, T., Thalmann, J. K., Inhester, B., et al. 2012, Sol. Phys., 281, 37
* Wiegelmann, T., & Sakurai, T. 2021, Living Rev. Sol. Phys., 18, 1

## Acknowledgement

This code largely stems from the C-language implementation of the NLFFF optimization by 
Thomas Wiegelmann (MPS Göttingen). Final tuning of the implementation was performed using
the assistance of LLM tools (Claude.ai, Anthropic), the initial version of this repository was also
created by the same LLM tool. 

The code was created within the tasks of the Czech-German bilateral grant, funded by the Czech Science
Foundation under the project 23-07633K and by the Deutsche Forschungsgemeinschaft under
the project BE 5771/3-1 (eBer-23 13412).

## Licence

This code is released under the [`GPL-3.0 license`](LICENSE).
