# Surface Green Function and Numerical Kernel

!!! overview "Numerical Architecture at a Glance"

    The [diffuse-field H/V page](index.md) requires the surface compliance
    $C(k)$ — surface displacement per unit surface stress — across horizontal
    wavenumbers $k$ at each frequency. Both the Python reference
    (`NativeDiffuseFieldSolver`) and the compiled Fortran kernel
    (`FortranDiffuseFieldSolver`) evaluate the exact same physics in four
    stages:

    1. **Plane waves & radiation branch.** Up- and down-going P, SV, and SH
       waves per layer with a scale-invariant radiation-branch rule (§1).
    2. **Surface compliance $C(k)$.** Either the global block-bidiagonal
       boundary system (Python reference) or its algebraically identical
       **$O(N)$ bottom-up subspace/impedance recursion** (Fortran kernel),
       using only decaying exponentials $e^{-\gamma h}$ (§2).
    3. **Surface-wave poles.** `disba` tracks mode seeds once per model
       (`phase_velocity_seed_matrix_km_s`); each root is refined on $C(k)$
       itself via local seed-neighbour bracketing + Brent's method, and
       residues are evaluated by central difference (§3).
    4. **Body-wave integral.** Adaptive QUADPACK QK15 quadrature on segments
       split at every layer branch point along $k(1 - i\varepsilon)$ (§4).

```mermaid
flowchart TD
    subgraph Seed["Python Seed Layer (dispersion.py)"]
        D["disba PhaseDispersion\n(1 instance/model, early break on cut-off)"]
    end
    subgraph Kernel["Fortran Kernel (hvsr_core.f90, -O3)"]
        SW["surface_wave_contributions\nLocal bracket + Brent -> central diff residue"]
        BW["body_wave_contributions\nAdaptive QK15 on branch-point segments"]
        PSV["psv_surface_compliance\nO(N) 4x2 subspace recursion (stack 4x4)"]
        SH["sh_surface_compliance\nO(N) homogeneous (p, q) recursion"]
        SW --> PSV
        SW --> SH
        BW --> PSV
        BW --> SH
    end
    D --> SW
```

## 1. Conventions and Radiation Branch

Time dependence $e^{-i\omega t}$, horizontal propagation $e^{ikx}$, $z$
positive downwards from the free surface. In a layer with velocity $v$, the
vertical decay wavenumber is

$$
\gamma_v = \sqrt{k^2 - \omega^2 / v^2}, \qquad
\operatorname{Re}\gamma_v \ge 0, \quad
\operatorname{Im}\gamma_v < 0 \text{ if } \operatorname{Re}\gamma_v = 0,
$$

so $e^{-\gamma_v z}$ either decays with depth or radiates energy downwards.
Numerically, the principal square root ($\operatorname{Re} \ge 0$) is negated
only when $\operatorname{Im}\gamma_v > 0$ and $\operatorname{Re}\gamma_v$
is within the round-off of the radicand:

$$
|\operatorname{Re}\gamma_v|\,|\gamma_v| \le 16\,\epsilon\,(|k|^2 + \omega^2 / v^2).
$$

This criterion is relative (independent of units) and identical in Python and
Fortran. The P-SV state vector is $(u_x, u_z, \sigma_{xz}, \sigma_{zz})$; with
$e^{sz}$, $s = \mp\gamma$, a P wave and an SV wave contribute the columns

$$
\mathbf{p} = \begin{pmatrix} ik \\ s \\ 2i\mu ks \\ (\lambda + 2\mu)s^2 - \lambda k^2 \end{pmatrix},
\qquad
\mathbf{s} = \begin{pmatrix} -s \\ ik \\ -\mu(s^2 + k^2) \\ 2i\mu ks \end{pmatrix},
$$

($\mu = \rho\beta^2$, $\lambda = \rho\alpha^2 - 2\mu$), and SH contributes
$(u_y, \sigma_{yz}) = (1,\ \mu s)$. $C(k)$ is the $2\times 2$ matrix of surface
$(u_x, u_z)$ for unit surface $(\sigma_{xz}, \sigma_{zz})$, and $C_{yy}$ is
the SH scalar. Units: km, km/s, g/cm³, Hz throughout.

## 2. Surface Compliance: From Global Matrix to $O(N)$ Recursion

In layer $j$ (thickness $h_j$), down-going waves are referenced to the layer
top ($\propto e^{-\gamma(z - z_j^{\text{top}})}$) and up-going waves to the
layer bottom ($\propto e^{+\gamma(z - z_j^{\text{bot}})}$). Every exponential
has modulus $\le 1$ inside its layer — avoiding the $e^{+\gamma h}$ overflow
of Thomson–Haskell products even for a 100 km layer at 50 Hz and
$k = 400\text{ km}^{-1}$.

### Python Reference (`propagator.py`): Global Boundary System

The pure Python reference assembles the full welded-interface linear system:
$4(N-1)+2$ unknowns for P-SV (two free-surface stress rows + four continuity
rows per interface) and $2(N-1)+1$ unknowns for SH, solved once for both unit
surface loads. This is simple and transparent, but dense elimination scales as
$O(N^3)$.

### Fortran Kernel (`hvsr_core.f90`): $O(N)$ Bottom-Up Recursion

Because the global matrix is block-bidiagonal, block elimination from the
half-space up to the free surface yields an **algebraically identical** $O(N)$
algorithm with zero heap allocations:

- **P-SV (`psv_surface_compliance`):** Start from the $4\times 2$ half-space
  down-going basis $H_N$. Walking upwards from $j = N-1$ to $1$, solve one
  stack-allocated $4\times 4$ linear system with 2 right-hand sides
  (`solve_4x4_2rhs`) enforcing continuity at $z_j$:

$$
\begin{bmatrix} B_j^{\uparrow} & -H_{j+1} \end{bmatrix}
\begin{bmatrix} \tilde{R}_j \\ \tilde{T}_j \end{bmatrix}
= -B_j^{\downarrow},
\qquad
H_j = T_j^{\downarrow} + T_j^{\uparrow}\,\tilde{R}_j,
$$

  followed by column normalization of $H_j$ (which leaves the subspace
  invariant). At $z = 0$, partitioning $H_1 = \begin{bmatrix} U_1 \\ S_1 \end{bmatrix}$
  gives $C_{\text{PSV}}(k) = U_1 S_1^{-1}$ via an analytic $2\times 2$ inverse.
- **SH (`sh_surface_compliance`):** Propagate a normalized homogeneous pair
  $(p, q)$ representing impedance $Z = \sigma_{yz} / u_y = p / q$ from the
  half-space ($p_N = -\mu_N\gamma_N$, $q_N = 1$) to the free surface using
  only $e_2 = e^{-2\gamma_j h_j}$ (zero internal divisions), with an analytic
  Taylor branch for $|\gamma_j h_j| < 10^{-6}$, returning $C_{yy} = q_1 / p_1$.

### Normal-Incidence Analytic Check ($k = 0$)

At $k = 0$, a single layer over a half-space has the closed form
([Appendix](#appendix-normal-incidence-closed-form)): with $Z = \rho v$ and
$\theta = \omega H / v_1$,

$$
\boxed{\;-\omega Z_N \operatorname{Im}C(0) = \frac{Z_N^2}{Z_N^2\cos^2\theta + Z_1^2\sin^2\theta}\;}
\label{eq:normal}
$$

with $v = \beta$ for $C_{xx}, C_{yy}$ and $v = \alpha$ for $C_{zz}$, peaking
at $f_n = (2n+1)v_1 / 4H$ with value $(Z_N / Z_1)^2$.

![Normal-incidence compliance against the closed form](img/normal_incidence.svg#only-light)
![Normal-incidence compliance against the closed form](img/normal_incidence-dark.svg#only-dark)

*Model of the [H/V page](index.md) (50 m, $\beta_1$ = 0.2, $\alpha_1$ =
0.6 km/s over $\beta_N$ = 1.0, $\alpha_N$ = 2.0 km/s). Package
`psv_surface_compliance` and `sh_surface_compliance` at $k=0$ against
eq. $\eqref{eq:normal}$: maximum relative difference $1.1\times10^{-14}$.
Dotted: $(2n+1)\beta_1/4H$ and $\alpha_1/4H$. Script:
`docs/hvsr/scripts/normal_incidence.py`.*

## 3. Surface-Wave Poles

For $k > \omega / \beta_N$, Rayleigh poles are the zeros of
$\operatorname{Re}[1/\det C(k)]$ and Love poles those of
$\operatorname{Re}[1/C_{yy}(k)]$.

1. **Seed matrix (`dispersion.py`).** `phase_velocity_seed_matrix_km_s` builds
   one `disba.PhaseDispersion` instance (Dunkin's method, step
   `dispersion_step_km_s`, default `0.001` km/s) per model and traces modes
   $0, 1, \dots$ over all sorted periods in one call per mode, stopping early
   at the first mode with no roots.
2. **Root refinement.** Within $\pm 3 \times \text{dc}$ around each `disba`
   seed, the Fortran kernel (`refine_surface_root`) first probes tight
   expanding brackets around the seed ($10^{-6}$ to $2\times 10^{-3}$ relative
   steps) and refines any sign change to $10^{-12}$ with Brent's method
   (`brent_surface_root`, typically 6–10 evaluations vs ~105 for the previous
   65-point scan + bisection), falling back to a 65-point uniform scan if no
   local sign change is found. This resolves narrow high-mode zeros (such as
   Rayleigh mode 7 at 3.57 Hz on the four-layer test model) consistently with
   the Python solver.
3. **Residue.** With $h = 10^{-5}\,k_n$ (`residue_step_fraction`),

$$
\operatorname{Res}_{k_n} C \approx \frac{h}{2}\,\big[C(k_n + h) - C(k_n - h)\big],
$$

   exact for $R_n / (k - k_n)$ plus a constant, with error
   $O(h^2 C''_{\text{reg}})$.

A mode whose root cannot be refined, or whose diagonal residue is complex or
negative beyond $10^{-8}$, is omitted and recorded as a `ContributionIssue`
(marking that frequency `INCOMPLETE`).

![The compliance along k at 1 Hz](img/k_plane.svg#only-light)
![The compliance along k at 1 Hz](img/k_plane-dark.svg#only-dark)

*$|C|$ at 1 Hz against horizontal slowness $k/\omega$. Shaded: the
body-wave interval, split at $1/\alpha_N$. The Rayleigh and Love poles (red)
lie beyond $1/\beta_N$, where $C_{xx}$, $C_{zz}$ and $C_{yy}$ are real to
$1.5\times10^{-11}$. The peak inside the interval is the near-real leaky pole
discussed on the [H/V page](index.md#6-peak-height-near-f0-and-adaptive-body-wave-quadrature).
Script: `docs/hvsr/scripts/k_plane.py`.*

## 4. Body-Wave Integral

With $u = k\beta_N / \omega \in (0, 1)$, the interval is split at every
layer branch point $u = \beta_N / v_j$ ($v_j \in \{\alpha_j, \beta_j\}$)
where a vertical wavenumber switches between real and imaginary. On each
segment, a 15-point Gauss–Kronrod rule (QUADPACK QK15) returns the integral
and error estimate $|K_{15} - G_7|$ against the embedded 7-point Gauss rule.
The segment with the largest error relative to the target is bisected
(left half replaces it, right half appended — identical ordering in Python and
Fortran) until every component ($C_{xx}, C_{zz}, C_{yy}$) satisfies

$$
\sum |K_{15} - G_7| \le \text{body\_quadrature\_rtol} \times \Big|\operatorname{Im}\!\int\Big|.
$$

Error is measured on the **complex** integrand so that a narrow leaky-mode
peak cannot hide between quadrature nodes (its real part carries a broad
$1/(k - k_p)$ tail). Reaching `body_quadrature_max_intervals` (default `4000`)
keeps the integral and marks the frequency `INCOMPLETE`.

The contour is $k(1 - i\varepsilon)$ with $\varepsilon =$
`contour_shift_fraction` $= 10^{-8}$ (the outgoing side of the branch cuts).
Bias scales linearly as $|\delta I / I| \approx 10\text{–}80\,\varepsilon$,
keeping the default bias well below `body_quadrature_rtol`. Negative spectral
energy beyond round-off raises `RuntimeError`.

## 5. Fortran Kernel Build and Verification

`src/seisforge/hvsr/_fortran_src/hvsr_core.f90` is built via `f2py` + `meson`:

```bash
python -m pip install -e ".[hvsr-fortran]"
python tools/build_hvsr_fortran.py
```

`build_hvsr_fortran.py` sets `FFLAGS="-O3"` by default (when unset in the
environment). On a 15-layer × 30-frequency model (20R + 20L + body waves),
the $O(N)$ recursion + local-bracket Brent + `-O3` build reduces the Fortran
surface-wave kernel from ~661 ms to **~2.2 ms** and body-wave quadrature from
~1,200 ms to **~52 ms**, matching `NativeDiffuseFieldSolver` to
$\sim 1\times 10^{-10}$ (see the [full scaling table](index.md#3-solvers-and-measured-performance)).

!!! verified "Verified"

    - Radiation-branch rule in arbitrary units (`tests/test_hvsr_diagnostics.py`).
    - Body-wave integral against `scipy` QAGS near the leaky pole and linear $\varepsilon$ bias; normal-incidence compliance at $k = 0$ against eq. $\eqref{eq:normal}$; finiteness for thick high-frequency layers; half-space frequency independence; body-wave H/V within 0.03 % of HV-DFA 1.0 (`tests/test_hvsr_body_waves.py`).
    - Fortran $O(N)$ kernel against native: body-wave terms to $10^{-10}$, surface-wave terms and H/V to $10^{-9}$, including narrow high-mode roots (`tests/test_hvsr_fortran.py`).

!!! unverified "Not verified"

    - Residue step against an analytic layered-model residue (checked indirectly via single-mode ellipticity and HV-DFA agreement).
    - Formal proof that the complex error estimate catches every possible near-real pole (demonstrated on the leaky-pole benchmark).

## Module Entry Points

Low-level functions live in `seisforge.hvsr.propagator`
(`psv_surface_compliance`, `sh_surface_compliance`), `seisforge.hvsr.modes`
(`surface_wave_green_contributions`), `seisforge.hvsr.body_waves`
(`body_wave_green_contributions`, `predict_body_wave_hvsr`), and
`seisforge.hvsr.fortran` (`fortran_surface_wave_green_contributions`,
`fortran_body_wave_green_contributions`). For parameter tables and usage, see
the [HVSR overview page](index.md#2-parameter-reference).

## Appendix: Normal-Incidence Closed Form

At $k = 0$ the SH problem in a layer of thickness $H$ is
$u = Ae^{i\kappa z} + Be^{-i\kappa z}$ ($\kappa = \omega/\beta_1$) over a
half-space with down-going impedance $\sigma_{yz} = i\omega Z_N u$
($s = -\gamma = i\omega/\beta_N$). Carrying this impedance to the surface
gives

$$
\frac{\sigma_{yz}(0)}{u(0)} = i\omega Z_s, \qquad
Z_s = Z_1\,\frac{Z_N\cos\theta - iZ_1\sin\theta}{Z_1\cos\theta - iZ_N\sin\theta},
$$

so $C(0) = 1 / (i\omega Z_s)$ and
$-\omega\operatorname{Im}C(0) = \operatorname{Re}(1/Z_s) = Z_N / (Z_N^2\cos^2\theta + Z_1^2\sin^2\theta)$,
which is eq. $\eqref{eq:normal}$. SV ($C_{xx}$) is identical; P ($C_{zz}$)
replaces $\beta$ by $\alpha$.

## References

- Dunkin, J. W. (1965). Computation of modal solutions in layered, elastic
  media at high frequencies. *Bulletin of the Seismological Society of
  America*, 55(2), 335–358.
  [doi:10.1785/BSSA0550020335](https://doi.org/10.1785/BSSA0550020335)
- [disba](https://github.com/keurfonluu/disba): surface-wave dispersion code
  used for mode seeds.
- Diffuse-field H/V theory: [H/V page](index.md#references).
