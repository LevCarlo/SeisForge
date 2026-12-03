# Diffuse-Field H/V Forward Modelling

!!! overview "Scope, Architecture, and Relation to Measurement & Inversion"

    In a diffuse wavefield, the mean power of ground motion at a point is
    proportional to the imaginary part of the elastodynamic Green function
    with source and receiver at that point (Sánchez-Sesma et al. 2011).
    `seisforge.hvsr` predicts the H/V spectral ratio of an isotropic 1-D
    layered half-space from the velocity–density profile alone — no source
    distribution enters.

    - **Forward backends.** `FortranDiffuseFieldSolver` (recommended for MCMC
      and batch sweeps; $O(N)$ bottom-up compliance recursion + Brent root
      refinement, ~44–176 ms per 30-frequency call) and
      `NativeDiffuseFieldSolver` (pure Python reference, identical equations),
      plus `HVDFAReferenceSolver` (adapter for an external HV-DFA binary).
    - **Observed HVSR curves.** For measuring observed HVSR curves from
      3-component SDS archives using the same horizontal-component convention,
      see [HVSR Measurement from SDS](measure.md).
    - **Joint inversion.** For inverting surface-wave dispersion together with
      diffuse-field HVSR via `seisforge inv disp-hvsr`, see
      [Inversion Forward Modelling](../inv/forward.md#2-forward-observables).

```mermaid
flowchart LR
    M["ElasticLayerModel\n(thickness_km, vp, vs, rho)"] --> S["disba PhaseDispersion\n(mode seeds 0..N-1)"]
    M --> BW["Body-Wave QK15\n0 < k < omega / Vs_N"]
    S --> SW["Surface-Wave Poles\nBrent refine + residue"]
    BW --> G["GreenFunctionContributions\n(6 terms + ContributionIssues)"]
    SW --> G
    G --> P["DiffuseFieldPrediction\n(hvsr, horizontal_definition, diagnostics)"]
```

## 1. Quick Start

### Python API

```python
import numpy as np
from seisforge.hvsr import (
    DiffuseFieldSettings,
    ElasticLayerModel,
    FortranDiffuseFieldSolver,
    NativeDiffuseFieldSolver,
    fortran_extension_available,
    predict_diffuse_field_hvsr,
)

# Finite layers from surface downwards; last entry of vp/vs/rho is the half-space.
model = ElasticLayerModel(
    thickness_km=[0.05],
    vp_km_s=[0.6, 2.0],
    vs_km_s=[0.2, 1.0],
    density_g_cm3=[1.8, 2.2],
)
frequencies_hz = np.geomspace(0.2, 10.0, 60)
settings = DiffuseFieldSettings(
    max_rayleigh_modes=20,
    max_love_modes=20,
    include_body_waves=True,
    horizontal_definition="sum",
)
solver = (
    FortranDiffuseFieldSolver()
    if fortran_extension_available()
    else NativeDiffuseFieldSolver()
)
prediction = predict_diffuse_field_hvsr(
    model, frequencies_hz, solver=solver, settings=settings
)
```

### Building the Optional Fortran Extension

The compiled Fortran kernel (`_hvsr_fortran`) is optional for small standalone
forward runs, but **strongly recommended** for MCMC inversion or large model
sweeps (23×–133× faster than the pure Python solver):

```bash
python -m pip install -e ".[hvsr-fortran]"
python tools/build_hvsr_fortran.py
```

`tools/build_hvsr_fortran.py` compiles
`src/seisforge/hvsr/_fortran_src/hvsr_core.f90` with `FFLAGS="-O3"` by default
(unless `FFLAGS` is already set in the environment).

### Standalone CLI Template

```bash
seisforge init hvsr-forward my_site && cd my_site && python hvsr_forward.py config.yml
```

`seisforge init` creates a runnable `hvsr_forward.py` and `config.yml`. The
model file has one row per layer (`thickness_km vp_km_s vs_km_s density_g_cm3`;
the last row is the half-space and its thickness column is ignored):

```yaml
model_file: data/model.txt
frequency_hz: {min: 0.2, max: 10.0, count: 100}   # log-spaced
output_file: output/hvsr.dat                      # not overwritten if present
settings: {include_body_waves: true}              # optional, DiffuseFieldSettings
```

Example with a known answer: `examples/05_hvsr_forward`.

## 2. Parameter Reference

Physics choices (`DiffuseFieldSettings`) are separated from numerical accuracy
controls (fields on each solver) so a solver never silently accepts a control
it ignores.

### Physics Settings (`DiffuseFieldSettings`)

| Parameter | Default | Allowed values | Meaning |
|---|---|---|---|
| `max_rayleigh_modes` | `20` | `>= 0` | Rayleigh modes $0, 1, \dots$ whose pole residues are summed (`0` omits Rayleigh). Stops early at the first mode with no root. |
| `max_love_modes` | `20` | `>= 0` | Love modes $0, 1, \dots$ whose pole residues are summed (`0` omits Love). Stops early at the first mode with no root. |
| `include_body_waves` | `True` | `bool` | Add the P-SV and SH body-wave integral over $0 < k < \omega/\beta_N$. At least one surface or body term must be enabled. |
| `horizontal_definition` | `"sum"` | `"sum"` \| `"mean"` | `"sum"` uses $\sqrt{(E_1 + E_2)/E_3}$ (Sánchez-Sesma et al. 2011; HV-DFA); `"mean"` divides by $\sqrt{2}$. |

Setting `max_rayleigh_modes=0, max_love_modes=0, include_body_waves=True`
produces the body-wave-only approximation (`approximation="body_waves_only"`);
`include_body_waves=False` produces surface waves only.

### Numerical Controls (`NativeDiffuseFieldSolver` & `FortranDiffuseFieldSolver`)

| Parameter | Default | Valid range | MCMC preset | Role & sensitivity |
|---|---|---|---|---|
| `body_quadrature_rtol` | `1e-6` | `[1e-12, 0.1]` | `1e-4` | Adaptive QK15 relative error target per body-wave term. `1e-4` changes H/V by $< 4\times 10^{-4}$ while cutting body-wave cost. |
| `body_quadrature_max_intervals` | `4000` | `>= 1` | `4000` | Cap on adaptive sub-intervals per frequency; hitting it marks the frequency `INCOMPLETE`. |
| `contour_shift_fraction` | `1e-8` | `(0, 0.1)` | `1e-8` | Complex path shift $\varepsilon$ in $k(1 - i\varepsilon)$; bias scales linearly as $\sim 10\text{–}100\,\varepsilon$. |
| `dispersion_step_km_s` | `0.001` | `> 0` | `0.005` | Phase-velocity step `dc` passed to `disba` for mode seeds. `0.005` speeds up `disba` ~3–4× with $< 10^{-10}$ H/V difference after Brent refinement. |
| `residue_step_fraction` | `1e-5` | `[1e-8, 1e-2]` | `1e-5` | Central-difference step $h / k_n$ for pole residues; error is $O(h^2)$. |

`HVDFAReferenceSolver` exposes its own external-binary controls instead:
`body_wave_wavenumbers` (`100`, `-nks`), `precision_percent` (`0.1`, `-prec`),
`sh_damping` (`0.0`, `-ash`), and `psv_damping` (`0.0`, `-apsv`).

### Diagnostics Contract (`ForwardStatus` & `ContributionIssue`)

Every frequency in `prediction.diagnostics` carries an explicit status so
silent numerical dropouts cannot corrupt an inversion:

| Status | Meaning | Behaviour in `seisforge inv disp-hvsr` |
|---|---|---|
| `ForwardStatus.OK` | Every requested surface mode and body-wave term converged. | Accepted into likelihood. |
| `ForwardStatus.INCOMPLETE` | H/V is finite, but at least one mode failed root/residue refinement or body quadrature hit `body_quadrature_max_intervals`. Details live in `diagnostics[i].issues` and `contributions.issues`. | Rejected ($\ln L = -\infty$) by default (`allow_incomplete: false`). |
| `ForwardStatus.INVALID` | H/V is `NaN` (e.g., zero vertical energy). | Always rejected ($\ln L = -\infty$). |

Note that a higher mode beyond its cut-off frequency (no `disba` seed) is
physically absent and is **not** an issue.

## 3. Solvers and Measured Performance

| Solver | Implementation | Dependencies | Returns 6 Green terms? |
|---|---|---|---|
| `FortranDiffuseFieldSolver` | $O(N)$ Fortran 90 kernel (`hvsr_core.f90`) + `disba` seed matrix | `disba` + compiled `_hvsr_fortran` | Yes |
| `NativeDiffuseFieldSolver` | Pure Python/NumPy reference ([Green-function page](green_function.md)) | `disba` | Yes |
| `HVDFAReferenceSolver` | External HV-DFA binary (García-Jerez et al. 2016; CC BY-NC, not bundled) | User-supplied executable | No (H/V only) |

### Scaling Benchmark (30 log-spaced frequencies, 0.2–10 Hz, 20R + 20L + body waves)

Measured warm wall-clock time on Apple Silicon (linearly graded stack from
$V_s = 0.3$ to $3.2\text{ km/s}$ over $0.7\text{ km}$, $V_p/V_s = 2$):

| Layers $N$ | `Native` (default) | `Fortran` (default: `dc=0.001, rtol=1e-6`) | `Fortran` (MCMC: `dc=0.005, rtol=1e-4`) | Max rel. diff (`Fortran` vs `Native`) | Max rel. diff (MCMC vs default) |
|---:|---:|---:|---:|---:|---:|
| 5 | 3,304 ms | **140.6 ms** (23×) | **43.5 ms** (76×) | $3.03\times 10^{-11}$ | $6.94\times 10^{-7}$ |
| 15 | 8,353 ms | **314.7 ms** (27×) | **93.4 ms** (89×) | $1.18\times 10^{-10}$ | $1.78\times 10^{-6}$ |
| 30 | ~23,382 ms | **527.2 ms** (44×) | **175.5 ms** (133×) | $1.22\times 10^{-10}$ | $3.81\times 10^{-4}$ |

**Operational takeaway for MCMC:**
- Doubling the layer count from 15 to 30 increases `Fortran` runtime by only
  **1.88×** (linear $O(N)$ scaling), whereas `Native` scales super-linearly
  due to dense $(4N+2)\times(4N+2)$ solves.
- With the MCMC preset (`dispersion_step_km_s: 0.005`,
  `body_quadrature_rtol: 1e-4`) and 4 parallel chains (`executor: process`),
  a 15-layer model runs at **~40 evaluations/s** (~6–7 minutes for 16,000
  MCMC steps), with forward error orders of magnitude below typical observed
  HVSR uncertainty ($\sigma_{\ln} \sim 0.05\text{–}0.20$).

## 4. Physical Formulation

![H/V of a layer over a half-space and its six terms](img/hvsr_contributions.svg#only-light)
![H/V of a layer over a half-space and its six terms](img/hvsr_contributions-dark.svg#only-dark)

*One layer (50 m, $\beta_1$ = 0.2 km/s, $\alpha_1$ = 0.6 km/s,
$\rho_1$ = 1.8 g/cm³) over a half-space ($\beta_N$ = 1.0, $\alpha_N$ = 2.0,
$\rho_N$ = 2.2), native solver with default settings. (a) H/V; the peak,
12.0 at 0.96 Hz on this grid, lies within 5 % of $f_0=\beta_1/4H$ = 1 Hz
(its height converged: §6). (b) The six terms of eq. $\eqref{eq:energies}$.
The script also checks the scaling $H\to2H$, $f\to f/2$ ($4\times10^{-13}$)
and the $\sqrt{2}$ between the two horizontal definitions. Script:
`docs/hvsr/scripts/hvsr_contributions.py`.*

### 4.1 Why H/V is a Ratio of Green Functions { #1-why-hv-is-a-ratio-of-green-functions }

In a diffuse (equipartitioned) wavefield, the power spectrum of displacement
component $i$ at $\mathbf{x}$ is

$$
E_i(\mathbf{x},\omega) \propto \operatorname{Im} G_{ii}(\mathbf{x},\mathbf{x};\omega),
$$

with a common proportionality factor across all components. H/V is therefore

$$
\boxed{\;\frac{H}{V} = \sqrt{\frac{\operatorname{Im}G_{11}+\operatorname{Im}G_{22}}{\operatorname{Im}G_{33}}}
= \sqrt{\frac{2\operatorname{Im}G_{11}}{\operatorname{Im}G_{33}}}\;}
\label{eq:hv}
$$

because a 1-D medium makes the two horizontal components equal. This
`horizontal_definition="sum"` (default) matches Sánchez-Sesma et al. (2011)
and HV-DFA; `"mean"` divides eq. $\eqref{eq:hv}$ by $\sqrt{2}$.

### 4.2 Surface Waves and Body Waves

Let $C_{ij}(k)$ be the surface displacement per unit surface stress
$\sigma_{iz}$ (applied load $-\sigma_{iz}$). A Hankel transform at zero
offset, azimuthal averaging, and the Sokhotski–Plemelj formula at each pole
([Appendix A](#appendix-a-poles-and-the-body-wave-interval)) give
$\operatorname{Im}G_{ii} = E_{ii}/2\pi$ with

$$
\begin{aligned}
E_{33} &= \underbrace{-\operatorname{Im}\!\int_0^{\omega/\beta_N}\! k\,C_{zz}\,dk}_{\text{P-SV body}}
\;\underbrace{-\;\pi\sum_{n\in R} k_n \operatorname{Res}_{k_n} C_{zz}}_{\text{Rayleigh}},\\
2E_{11} &= \underbrace{-\operatorname{Im}\!\int_0^{\omega/\beta_N}\! k\,C_{xx}\,dk}_{\text{P-SV body}}
\;\underbrace{-\;\operatorname{Im}\!\int_0^{\omega/\beta_N}\! k\,C_{yy}\,dk}_{\text{SH body}}\\
&\quad\;\underbrace{-\;\pi\sum_{n\in R} k_n \operatorname{Res}_{k_n} C_{xx}}_{\text{Rayleigh}}
\;\underbrace{-\;\pi\sum_{n\in L} k_n \operatorname{Res}_{k_n} C_{yy}}_{\text{Love}},
\end{aligned}
\label{eq:energies}
$$

and $H/V=\sqrt{2E_{11}/E_{33}}$. `GreenFunctionContributions` stores the six
terms, each horizontal one already halved (`rayleigh_horizontal`,
`love_horizontal`, `psv_horizontal`, `sh_horizontal`; `rayleigh_vertical`,
`psv_vertical`). For $k<\omega/\beta_N$ at least one wave radiates into the
half-space (body waves and leaky modes); for $k>\omega/\beta_N$, $C$ is real
and power enters $\operatorname{Im}G$ solely through surface-wave poles $k_n$.

## 5. Three Analytic Limits

**One Rayleigh mode gives its ellipticity.** The residue of $C$ at a single
mode has rank one with diagonal entries in the ratio $u_x^2 : u_z^2$
([Appendix B](#appendix-b-one-mode-gives-its-ellipticity)). With
$\chi = |u_x/u_z|$, eq. $\eqref{eq:energies}$ reduces to

$$
\boxed{\;\frac{H}{V}\Big|_{\text{one Rayleigh mode}} = \chi\;}
$$

![Rayleigh-only H/V equals the ellipticity](img/rayleigh_ellipticity.svg#only-light)
![Rayleigh-only H/V equals the ellipticity](img/rayleigh_ellipticity-dark.svg#only-dark)

*Native solver with only Rayleigh mode 0, against `disba.Ellipticity`:
relative difference below $6\times10^{-5}$ except at the $u_z=0$ singularity
next to $f_0$ (362 vs 353). Poisson half-space ($\alpha=\sqrt3\,\beta$):
0.681250 against the Rayleigh equation. Script:
`docs/hvsr/scripts/rayleigh_ellipticity.py`.*

**A half-space has no length scale.** $C(k)$ depends on $k$ and $\omega$ only
through $k/\omega$ and $\omega H/v$, so H/V of a homogeneous half-space is
frequency independent (Poisson solid: 1.3256 with surface waves, 2.097 from
body waves alone). Scaling all thicknesses by $\lambda$ shifts every feature
from $f$ to $f/\lambda$.

**A soft layer resonates near $f_0 = \beta_1 / 4H$.** At vertical incidence
the SH and SV compliances peak at $f_n = (2n+1)\beta_1 / 4H$ with power
amplification $(\rho_N\beta_N / \rho_1\beta_1)^2$
([Green-function page](green_function.md#2-surface-compliance-from-global-matrix-to-on-recursion)).
In the full diffuse field, oblique body waves and surface waves also enter:
in the first figure above, Love waves dominate horizontal power near $f_0$,
while the vertical Rayleigh term passes through zero at 0.99 Hz, leaving the
P-SV body-wave term as the denominator.

## 6. Peak Height near f0 and Adaptive Body-Wave Quadrature

![H/V near f0: fixed and adaptive quadrature](img/peak_convergence.svg#only-light)
![H/V near f0: fixed and adaptive quadrature](img/peak_convergence-dark.svg#only-dark)

*(a) H/V between 0.9 and 1.1 Hz from the fixed Gauss–Legendre rule used
before 0.2.0 (50, 100, 200 nodes per segment) and from the adaptive QK15
quadrature now used. (b) The P-SV horizontal integrand at 0.955 Hz and the
old 50 nodes. Script: `docs/hvsr/scripts/peak_convergence.py`.*

Near a mode cut-off, a leaky pole of $C(k)$ can approach the real axis inside
$0 < k < \omega/\beta_N$ (here Rayleigh mode 1 below its 1.08 Hz cut-off,
with peak half-width shrinking as $(f - f^*)^2$ down to $5\times 10^{-5}$ at
0.955 Hz). A fixed quadrature rule samples only the flanks and produces
spurious spikes of up to 3×.

SeisForge therefore uses adaptive Gauss–Kronrod (QK15) quadrature on segments
split at every layer branch point
([Green-function page, §4](green_function.md#4-body-wave-integral)),
measuring error on the **complex** integrand whose real part carries a broad
$1/(k - k_p)$ tail so near-real poles cannot hide between nodes. With this
rule, H/V near $f_0$ changes by $< 10^{-8}$ when `body_quadrature_rtol` is
tightened from $10^{-6}$ to $10^{-9}$.

<div class="assumptions" markdown>

| Assumption | Fails when | Symptom |
|---|---|---|
| Diffuse field (equipartitioned power) | Dominant nearby or directional sources; short records | Measured H/V differs in shape, not only in level |
| 1-D horizontal layering | Lateral velocity changes within ~1 wavelength | H/V varies with azimuth or between nearby stations |
| Elastic medium (no intrinsic $Q$) | Frequencies where anelastic attenuation dominates | Predicted peaks too high and narrow |

</div>

!!! verified "Verified"

    - Eq. $\eqref{eq:hv}$ and the $\sqrt{2}$ ratio of `"mean"` (`tests/test_hvsr_forward.py`).
    - Full native H/V within 1 % of HV-DFA 1.0 at 0.2 and 1 Hz on a four-layer model, and body-wave-only H/V within 0.03 % (`tests/test_hvsr_native.py`, `tests/test_hvsr_body_waves.py`).
    - Fortran $O(N)$ kernel against native: body-wave terms to $10^{-10}$, surface-wave terms and full H/V to $10^{-9}$ (measured $\sim 1\times 10^{-10}$ on 5–30 layers), including narrow high-mode roots (`tests/test_hvsr_fortran.py`).
    - Diagnostic contract (`INCOMPLETE` for skipped modes or unconverged quadrature; `tests/test_hvsr_diagnostics.py`).
    - Body-wave integral near the leaky pole at 0.955 and 0.97 Hz against `scipy` QAGS to $10^{-6}$ (`tests/test_hvsr_body_waves.py`).

!!! unverified "Not verified"

    - Real field data comparison (only synthetic benchmarks and HV-DFA reference values are in CI).
    - Models with strong low-velocity zones across many higher modes.
    - `test_upstream_hvdfa_regression` runs only when `SEISFORGE_HVDFA_EXECUTABLE` is set and checks finiteness and positivity.

## Appendix A: Poles and the Body-Wave Interval

A point stress at the surface origin gives, at zero offset,
$u_z = \frac{1}{2\pi}\int_0^\infty k\,C_{zz}(k)\,dk$ for a vertical stress and
$u_x = \frac{1}{2\pi}\int_0^\infty k\,\tfrac12[C_{xx}+C_{yy}](k)\,dk$ for a
horizontal one ($\langle\cos^2\rangle=\langle\sin^2\rangle=\tfrac12$). With
$e^{-i\omega t}$, outgoing waves place the poles $k_n$ just above the real
axis, so the integration path passes below them. Near a pole
$C\approx R_n/(k-k_n)$, and

$$
\frac{1}{x - i0 - k_n} = \mathrm{P}\frac{1}{x - k_n} + i\pi\,\delta(x - k_n).
$$

Above $\omega/\beta_N$, $C$ is real between poles, so the principal value
adds nothing to the imaginary part and each pole contributes $\pi k_n R_n$.
Below $\omega/\beta_N$ the integrand is complex and is integrated directly.
With $G = -C$ for the applied load, this yields eq. $\eqref{eq:energies}$.

## Appendix B: One Mode Gives Its Ellipticity

At a pole the homogeneous boundary problem has one solution with surface
displacement $\mathbf{a} = (u_x, u_z)$. Near the pole every surface stress
excites only that mode, so $C \approx \mathbf{a}\,\mathbf{b}^{\mathsf T} / (k - k_n)$:
the residue has rank one. By reciprocity $|b_x / b_z| = |a_x / a_z| = \chi$,
so $\operatorname{Res}C_{xx} / \operatorname{Res}C_{zz} = \chi^2$, and
eq. $\eqref{eq:energies}$ with one Rayleigh mode gives
$H/V = \sqrt{2 \cdot \tfrac12 \chi^2} = \chi$.

## References

- Sánchez-Sesma, F. J., et al. (2011). A theory for microtremor H/V spectral
  ratio: application for a layered medium. *Geophysical Journal
  International*, 186(1), 221–225.
  [doi:10.1111/j.1365-246X.2011.05064.x](https://doi.org/10.1111/j.1365-246X.2011.05064.x)
- García-Jerez, A., Piña-Flores, J., Sánchez-Sesma, F. J., Luzón, F., &
  Perton, M. (2016). A computer code for forward calculation and inversion of
  the H/V spectral ratio under the diffuse field assumption. *Computers &
  Geosciences*, 97, 67–78.
  [doi:10.1016/j.cageo.2016.06.016](https://doi.org/10.1016/j.cageo.2016.06.016)
  Program: [HV-DFA](https://github.com/agarcia-jerez/HV-DFA).
