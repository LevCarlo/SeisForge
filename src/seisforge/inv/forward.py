"""Forward modeling wrappers for single-station inversion.

The public functions accept SeisForge model objects and hide disba-specific
details. This keeps likelihoods and samplers independent from the forward
solver implementation.

Failure policy: a candidate model for which the solver cannot produce the
requested values raises `ForwardError`; the likelihood turns it into ``-inf``.
Any other exception (wrong input types, unsorted periods, a missing disba,
programming errors) propagates, so it stops a run instead of silently
rejecting every proposal.

How disba 0.7 fails (read from its source and checked with probe models):

- ``disba.DispersionError`` "failed to find root for fundamental mode" from
  ``PhaseDispersion``/``GroupDispersion`` when the fundamental-mode root search
  does not bracket a root. In 3000 random valid models (2-5 layers, Vs
  0.1-4.5 km/s in any order, Vp/Vs 1.0001-3, periods 0.05-60 s) 467 raised
  it and no other exception occurred; 454 of the 467 had a half-space slower
  than an overlying layer, the rest a layer with Vp/Vs < 1.2. None of 500
  models with Vs increasing downwards and Vp/Vs 1.5-2.2 failed
  (``tools/probe_disba_failures.py``). Also raised for periods of 1e4-1e5 s
  and for NaN velocities. Caught here.
- ``ZeroDivisionError`` from the numba-compiled solvers when a denominator
  vanishes; observed for a zero period (excluded by request validation).
  Treated as numerical breakdown for that model and caught here.
- Silent truncation, no exception: periods where a higher mode does not exist
  are dropped from the result, group velocities of models with a strong
  low-velocity layer can be cut short, and ``Ellipticity`` stops at the first
  period whose eigenproblem fails (it catches ``DispersionError`` itself).
  The likelihood detects the period mismatch and raises `ForwardError`.
- Non-finite values without an exception (an infinite layer thickness gives
  NaN ellipticity): `_check_finite` raises `ForwardError`.
- ``ValueError`` "period axis must be sorted" (phase and group) and bare
  ``TypeError``/``ValueError`` from disba's input checks (array lengths,
  algorithm name, ``dc``/``dt`` not float): caller errors, not caught.
- A layer with Vp < Vs made the phase-velocity search run for more than
  90 s without returning; `LayeredModel` rejects such models before any
  solver call.

Strong low-velocity layers, thin layers (1e-6 km), Vp/Vs = 20, very short
periods (1e-4 s) and a water layer (Vs = 0) solved without error in the
probes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from seisforge.inv.model import LayeredModel


ArrayLike = float | np.ndarray


class ForwardError(RuntimeError):
    """Raised when a forward calculation fails for a candidate model."""


def _solver_failures() -> tuple[type[Exception], ...]:
    """Exceptions of the disba solvers that mean "no solution for this model".

    See the module docstring; every other exception propagates. disba is
    imported lazily, as everywhere in SeisForge, to keep imports fast.
    """
    from disba import DispersionError

    return (DispersionError, ZeroDivisionError)


def _as_periods(periods: ArrayLike, *, name: str = "periods") -> np.ndarray:
    periods = np.asarray(periods, dtype=float)
    if periods.ndim == 0:
        periods = periods.reshape(1)
    if periods.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array.")
    if len(periods) == 0:
        raise ValueError(f"{name} cannot be empty.")
    if np.any(~np.isfinite(periods)) or np.any(periods <= 0):
        raise ValueError(f"{name} must contain positive finite values.")
    return periods


def _check_finite(values: np.ndarray, *, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(values)):
        raise ForwardError(f"{name} contains non-finite values.")
    return values


@dataclass(frozen=True)
class DispersionRequest:
    """Request for a surface-wave dispersion prediction."""

    periods: ArrayLike
    mode: int = 0
    wave: str = "rayleigh"
    kind: str = "phase"
    algorithm: str = "dunkin"
    dc: float = 0.005
    dt: float = 0.025

    def __post_init__(self):
        object.__setattr__(self, "periods", _as_periods(self.periods))
        wave = self.wave.lower()
        kind = self.kind.lower()
        if wave not in {"rayleigh", "love"}:
            raise ValueError("wave must be 'rayleigh' or 'love'.")
        if kind not in {"phase", "group"}:
            raise ValueError("kind must be 'phase' or 'group'.")
        if self.mode < 0:
            raise ValueError("mode must be non-negative.")
        object.__setattr__(self, "wave", wave)
        object.__setattr__(self, "kind", kind)


@dataclass(frozen=True)
class RayleighHVRequest:
    """Request for Rayleigh-wave HV/ellipticity prediction."""

    periods: ArrayLike
    mode: int = 0
    algorithm: str = "dunkin"
    dc: float = 0.005

    def __post_init__(self):
        object.__setattr__(self, "periods", _as_periods(self.periods))
        if self.mode < 0:
            raise ValueError("mode must be non-negative.")


@dataclass(frozen=True)
class DiffuseFieldHVRequest:
    """Request for diffuse-field H/V spectral ratio (DFA HVSR) prediction."""

    periods: ArrayLike
    horizontal_definition: str = "sum"
    max_rayleigh_modes: int = 20
    max_love_modes: int = 20
    include_body_waves: bool = True
    solver: str = "auto"
    allow_incomplete: bool = False
    dispersion_step_km_s: float = 0.001
    body_quadrature_rtol: float = 1.0e-6

    def __post_init__(self):
        object.__setattr__(self, "periods", _as_periods(self.periods))
        horizontal = str(self.horizontal_definition).lower()
        if horizontal not in {"sum", "mean"}:
            raise ValueError("horizontal_definition must be 'sum' or 'mean'.")
        object.__setattr__(self, "horizontal_definition", horizontal)
        if self.max_rayleigh_modes < 0 or self.max_love_modes < 0:
            raise ValueError("max_rayleigh_modes and max_love_modes must be non-negative.")
        if not isinstance(self.include_body_waves, bool):
            raise TypeError("include_body_waves must be a boolean.")
        if not isinstance(self.allow_incomplete, bool):
            raise TypeError("allow_incomplete must be a boolean.")
        if (
            self.max_rayleigh_modes == 0
            and self.max_love_modes == 0
            and not self.include_body_waves
        ):
            raise ValueError("At least one surface- or body-wave contribution is required.")
        solver = str(self.solver).lower()
        if solver not in {"auto", "fortran", "native"}:
            raise ValueError("solver must be 'auto', 'fortran', or 'native'.")
        object.__setattr__(self, "solver", solver)
        if not np.isfinite(self.dispersion_step_km_s) or self.dispersion_step_km_s <= 0.0:
            raise ValueError("dispersion_step_km_s must be positive and finite.")
        if not np.isfinite(self.body_quadrature_rtol) or not (
            1.0e-12 <= self.body_quadrature_rtol <= 1.0e-1
        ):
            raise ValueError("body_quadrature_rtol must lie in [1e-12, 0.1].")


HVRequest = RayleighHVRequest | DiffuseFieldHVRequest


@dataclass(frozen=True)
class ReceiverFunctionRequest:
    """Request for a synthetic P receiver function (see `seisforge.rf.synthetic`).

    ``gauss_a`` is the Gaussian parameter of ``exp(-w^2 / (4 a^2))``; the time
    axis is ``n * dt_s - time_shift_s`` (direct P at 0 s).
    """

    ray_parameter_s_per_km: float
    dt_s: float
    n_samples: int
    gauss_a: float
    time_shift_s: float = 5.0
    amplitude: str = "impulse"

    def __post_init__(self):
        if not 0 <= self.ray_parameter_s_per_km < 0.2:
            raise ValueError("ray_parameter_s_per_km must be in [0, 0.2) s/km.")
        if self.dt_s <= 0 or self.gauss_a <= 0 or self.n_samples < 2:
            raise ValueError("dt_s and gauss_a must be positive and n_samples >= 2.")


@dataclass(frozen=True)
class ReceiverFunctionPrediction:
    time_s: np.ndarray
    rf: np.ndarray
    ray_parameter_s_per_km: float
    gauss_a: float


@dataclass(frozen=True)
class DispersionPrediction:
    periods: np.ndarray
    velocity: np.ndarray
    mode: int
    wave: str
    kind: str


@dataclass(frozen=True)
class RayleighHVPrediction:
    periods: np.ndarray
    hv: np.ndarray
    mode: int
    observable: str = "rayleigh_ellipticity"


@dataclass(frozen=True)
class DiffuseFieldHVPrediction:
    periods: np.ndarray
    hv: np.ndarray
    horizontal_definition: str
    backend: str
    observable: str = "diffuse_field_hvsr"


HVPrediction = RayleighHVPrediction | DiffuseFieldHVPrediction

TWTT_PHASES = ("P", "S")


@dataclass(frozen=True)
class InterfaceTWTTRequest:
    """Request for zero-offset or constant-slowness two-way travel time to a model interface.

    Conventions
    -----------
    - ``interface_index`` identifies the boundary between segment
      ``interface_index`` and segment ``interface_index + 1`` using
      ``LayeredModel.segment_index`` (0 is the shallowest explicit interface,
      e.g. sediment-basement).
    - ``phases`` selects P-wave (``"P"``, using ``model.vp``) and/or S-wave
      (``"S"``, using ``model.vs``) two-way travel time.
    - ``slowness_s_per_km`` is horizontal ray parameter ``p >= 0`` in s/km.
      ``p = 0`` gives vertical incidence ``2 * sum(h_j / v_j)``; ``p > 0``
      gives ``2 * sum(h_j * sqrt(1/v_j^2 - p^2))`` (Snell's law for a 1D
      layered stack, capturing non-vertical incidence bias).
    """

    interface_index: int = 0
    phases: tuple[str, ...] = ("P", "S")
    slowness_s_per_km: float = 0.0

    def __post_init__(self):
        if not isinstance(self.interface_index, (int, np.integer)) or isinstance(
            self.interface_index, bool
        ):
            raise ValueError("interface_index must be an integer.")
        if int(self.interface_index) < 0:
            raise ValueError("interface_index must be non-negative.")
        object.__setattr__(self, "interface_index", int(self.interface_index))

        if isinstance(self.phases, str):
            raw_phases = (self.phases,)
        else:
            raw_phases = tuple(self.phases)
        if not raw_phases:
            raise ValueError("phases must not be empty.")
        normalized: list[str] = []
        for phase in raw_phases:
            p_str = str(phase).upper()
            if p_str not in TWTT_PHASES:
                raise ValueError(f"phase must be one of {TWTT_PHASES}, got {phase!r}.")
            if p_str in normalized:
                raise ValueError(f"Duplicate phase {p_str!r} in InterfaceTWTTRequest.")
            normalized.append(p_str)
        object.__setattr__(self, "phases", tuple(normalized))

        p = float(self.slowness_s_per_km)
        if not np.isfinite(p) or p < 0.0:
            raise ValueError("slowness_s_per_km must be finite and non-negative.")
        object.__setattr__(self, "slowness_s_per_km", p)


@dataclass(frozen=True)
class InterfaceTWTTPrediction:
    """Two-way travel time and normal-incidence impedance reflectivity at an interface."""

    phases: tuple[str, ...]
    twtt_s: np.ndarray
    reflectivity: np.ndarray
    interface_depth_km: float
    slowness_s_per_km: float = 0.0
    observable: str = "interface_twtt"


@dataclass(frozen=True)
class JointPrediction:
    dispersion: DispersionPrediction | None = None
    hv: HVPrediction | None = None


def predict_dispersion(
    model: LayeredModel,
    request: DispersionRequest,
) -> DispersionPrediction:
    """Predict Rayleigh/Love phase or group velocity with disba."""
    try:
        if request.kind == "phase":
            from disba import PhaseDispersion as Dispersion

            solver = Dispersion(
                *model.as_disba(),
                algorithm=request.algorithm,
                dc=float(request.dc),  # disba requires a Python float
            )
        else:
            from disba import GroupDispersion as Dispersion

            solver = Dispersion(
                *model.as_disba(),
                algorithm=request.algorithm,
                dc=float(request.dc),  # disba requires a Python float
                dt=float(request.dt),
            )

        result = solver(request.periods, mode=request.mode, wave=request.wave)
    except _solver_failures() as exc:
        raise ForwardError(f"Dispersion prediction failed: {exc}") from exc

    return DispersionPrediction(
        periods=np.asarray(result.period, dtype=float),
        velocity=_check_finite(result.velocity, name="dispersion velocity"),
        mode=result.mode,
        wave=result.wave,
        kind=result.type,
    )


def predict_rayleigh_hv(
    model: LayeredModel,
    request: RayleighHVRequest,
) -> RayleighHVPrediction:
    """Predict Rayleigh ellipticity used as the first CCF-HV forward observable."""
    try:
        from disba import Ellipticity

        solver = Ellipticity(
            *model.as_disba(),
            algorithm=request.algorithm,
            dc=float(request.dc),  # disba requires a Python float
        )
        result = solver(request.periods, mode=request.mode)
    except _solver_failures() as exc:
        raise ForwardError(f"Rayleigh HV prediction failed: {exc}") from exc

    return RayleighHVPrediction(
        periods=np.asarray(result.period, dtype=float),
        hv=_check_finite(result.ellipticity, name="rayleigh ellipticity"),
        mode=result.mode,
    )


def _select_diffuse_field_solver(
    solver: str,
    *,
    dispersion_step_km_s: float = 0.001,
    body_quadrature_rtol: float = 1.0e-6,
):
    from seisforge.hvsr import (
        FortranDiffuseFieldSolver,
        NativeDiffuseFieldSolver,
        fortran_extension_available,
    )

    kwargs = {
        "dispersion_step_km_s": float(dispersion_step_km_s),
        "body_quadrature_rtol": float(body_quadrature_rtol),
    }
    if solver == "native":
        return NativeDiffuseFieldSolver(**kwargs)
    if solver == "fortran":
        if not fortran_extension_available():
            raise RuntimeError(
                "Requested diffuse-field HVSR solver 'fortran', "
                "but the compiled Fortran extension is not available."
            )
        return FortranDiffuseFieldSolver(**kwargs)
    # solver == "auto"
    if fortran_extension_available():
        return FortranDiffuseFieldSolver(**kwargs)
    return NativeDiffuseFieldSolver(**kwargs)


def predict_diffuse_field_hv(
    model: LayeredModel,
    request: DiffuseFieldHVRequest,
) -> DiffuseFieldHVPrediction:
    """Predict diffuse-field H/V spectral ratio via ``seisforge.hvsr``."""
    from seisforge.hvsr import (
        DiffuseFieldSettings,
        ElasticLayerModel,
        ForwardStatus,
        predict_diffuse_field_hvsr,
    )

    solver = _select_diffuse_field_solver(
        request.solver,
        dispersion_step_km_s=request.dispersion_step_km_s,
        body_quadrature_rtol=request.body_quadrature_rtol,
    )
    try:
        elastic_model = ElasticLayerModel(
            thickness_km=model.thickness[:-1],
            vp_km_s=model.vp,
            vs_km_s=model.vs,
            density_g_cm3=model.rho,
        )
    except ValueError as exc:
        raise ForwardError(f"Diffuse-field HVSR model conversion failed: {exc}") from exc

    settings = DiffuseFieldSettings(
        max_rayleigh_modes=request.max_rayleigh_modes,
        max_love_modes=request.max_love_modes,
        include_body_waves=request.include_body_waves,
        horizontal_definition=request.horizontal_definition,
    )
    frequencies_hz = 1.0 / request.periods
    try:
        result = predict_diffuse_field_hvsr(
            elastic_model,
            frequencies_hz,
            solver=solver,
            settings=settings,
        )
    except (ZeroDivisionError, np.linalg.LinAlgError) as exc:
        raise ForwardError(f"Diffuse-field HVSR prediction failed: {exc}") from exc

    for diag in result.diagnostics:
        if diag.status == ForwardStatus.INVALID:
            raise ForwardError(
                f"Diffuse-field HVSR invalid at {diag.frequency_hz:.6g} Hz: {diag.message}"
            )
        if not request.allow_incomplete and diag.status != ForwardStatus.OK:
            detail = diag.message or "; ".join(issue.describe() for issue in diag.issues)
            raise ForwardError(
                f"Diffuse-field HVSR incomplete at {diag.frequency_hz:.6g} Hz: {detail}"
            )

    hv = _check_finite(result.hvsr, name="diffuse-field HVSR")
    return DiffuseFieldHVPrediction(
        periods=request.periods.copy(),
        hv=hv,
        horizontal_definition=result.horizontal_definition.value,
        backend=result.backend,
    )


def predict_hv(
    model: LayeredModel,
    request: HVRequest,
) -> HVPrediction:
    """Dispatch an H/V forward request to the Rayleigh or diffuse-field solver."""
    if isinstance(request, DiffuseFieldHVRequest):
        return predict_diffuse_field_hv(model, request)
    if isinstance(request, RayleighHVRequest):
        return predict_rayleigh_hv(model, request)
    raise TypeError(
        f"Expected RayleighHVRequest or DiffuseFieldHVRequest, got {type(request).__name__}."
    )


def predict_receiver_function(
    model: LayeredModel,
    request: ReceiverFunctionRequest,
) -> ReceiverFunctionPrediction:
    """Synthetic P receiver function using every layer's Vp, Vs, and density."""
    from seisforge.rf.synthetic import receiver_function

    try:
        time, rf = receiver_function(
            model.thickness,
            model.vp,
            model.vs,
            model.rho,
            request.ray_parameter_s_per_km,
            dt_s=request.dt_s,
            n_samples=request.n_samples,
            gauss_a=request.gauss_a,
            time_shift_s=request.time_shift_s,
            amplitude=request.amplitude,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ForwardError(f"Receiver function prediction failed: {exc}") from exc
    return ReceiverFunctionPrediction(
        time_s=time,
        rf=_check_finite(rf, name="receiver function"),
        ray_parameter_s_per_km=float(request.ray_parameter_s_per_km),
        gauss_a=float(request.gauss_a),
    )


def predict_joint(
    model: LayeredModel,
    dispersion_request: DispersionRequest | None = None,
    hv_request: HVRequest | None = None,
) -> JointPrediction:
    """Run all requested forward calculations for a model."""
    if dispersion_request is None and hv_request is None:
        raise ValueError("At least one forward request must be provided.")

    dispersion = (
        predict_dispersion(model, dispersion_request)
        if dispersion_request is not None
        else None
    )
    hv = predict_hv(model, hv_request) if hv_request is not None else None
    return JointPrediction(dispersion=dispersion, hv=hv)


def predict_interface_twtt(
    model: LayeredModel,
    request: InterfaceTWTTRequest,
) -> InterfaceTWTTPrediction:
    """Predict P/S two-way travel time and impedance reflectivity for a model interface.

    The interface is located via ``model.segment_index`` as the boundary between
    layers with ``segment_index <= request.interface_index`` (overburden) and
    ``segment_index > request.interface_index`` (substratum).

    Failure policy: raises `ForwardError` if ``model.segment_index`` is absent,
    the requested interface does not exist in the model, any overburden layer
    is a half-space (zero thickness), or ``request.slowness_s_per_km`` is
    critical/post-critical (``p >= 1 / v_j``) in any overburden layer.
    """
    if model.segment_index is None:
        raise ForwardError(
            "LayeredModel has no segment_index provenance; cannot locate interface."
        )
    seg = np.asarray(model.segment_index, dtype=int)
    if len(seg) != len(model.thickness):
        raise ForwardError("LayeredModel.segment_index length does not match layer count.")

    above_mask = seg <= request.interface_index
    below_mask = seg > request.interface_index
    if not np.any(above_mask) or not np.any(below_mask):
        raise ForwardError(
            f"Interface index {request.interface_index} is not present in model segments."
        )

    above_indices = np.flatnonzero(above_mask)
    below_indices = np.flatnonzero(below_mask)
    if int(above_indices[-1]) + 1 != int(below_indices[0]):
        raise ForwardError(
            f"Segments around interface {request.interface_index} are not contiguous."
        )

    thickness_above = model.thickness[above_mask]
    if np.any(thickness_above <= 0.0):
        raise ForwardError(
            f"Overburden above interface {request.interface_index} contains a zero-thickness layer."
        )

    i_above = int(above_indices[-1])
    i_below = int(below_indices[0])
    interface_depth_km = float(np.sum(thickness_above))
    p = request.slowness_s_per_km

    twtt_values = np.empty(len(request.phases), dtype=float)
    refl_values = np.empty(len(request.phases), dtype=float)
    for idx, phase in enumerate(request.phases):
        velocities = model.vp if phase == "P" else model.vs
        v_above = velocities[above_mask]
        radicand = 1.0 / (v_above**2) - p**2
        if np.any(radicand <= 0.0):
            raise ForwardError(
                f"Slowness {p:g} s/km is critical or post-critical for {phase} wave "
                f"above interface {request.interface_index}."
            )
        twtt_values[idx] = float(2.0 * np.sum(thickness_above * np.sqrt(radicand)))
        z_above = float(model.rho[i_above] * velocities[i_above])
        z_below = float(model.rho[i_below] * velocities[i_below])
        refl_values[idx] = float((z_below - z_above) / (z_below + z_above))

    return InterfaceTWTTPrediction(
        phases=request.phases,
        twtt_s=_check_finite(twtt_values, name="interface TWTT"),
        reflectivity=_check_finite(refl_values, name="interface reflectivity"),
        interface_depth_km=interface_depth_km,
        slowness_s_per_km=p,
    )
