"""Likelihood helpers for single-station surface-wave inversions.

Each observable contributes a Gaussian log likelihood. An observable may name a
sampled noise parameter holding ``log10 h``; its standard deviations are then
``h * sigma`` (a hierarchical noise scale as in Bodin et al. 2012, J. Geophys.
Res. 117, B02301):

    log L_k = -1/2 chi2_k / h_k^2 - N_k ln h_k,   chi2_k = sum (r_i / sigma_i)^2

Terms that depend on neither the model nor ``h`` are dropped. The ``N ln h``
term keeps ``h`` from growing to absorb any misfit: at fixed residuals ``log L``
is largest for ``h^2 = chi2 / N``. Without a noise parameter ``h = 1`` and the
likelihood is the plain ``-chi2 / 2``. A fixed ``weight`` multiplies the whole
term; a sampled noise scale replaces it, so the two are not combined.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from seisforge.inv.forward import (
    DiffuseFieldHVRequest,
    DispersionRequest,
    ForwardError,
    InterfaceTWTTRequest,
    RayleighHVRequest,
    predict_dispersion,
    predict_hv,
    predict_interface_twtt,
)
from seisforge.inv.model import LayeredModel


ArrayLike = float | np.ndarray
HV_SPACES = ("linear", "ln", "log10")


class LikelihoodTerm(Protocol):
    """Protocol for a pluggable Gaussian observable in joint inversion."""

    name: str
    noise_parameter: str | None

    @property
    def observable_axis(self) -> np.ndarray: ...

    @property
    def observed_values(self) -> np.ndarray: ...

    @property
    def sigma_values(self) -> np.ndarray: ...

    def evaluate_fit(
        self,
        model: LayeredModel,
        *,
        weight: float = 1.0,
        noise_scale: float = 1.0,
    ) -> ObservableFit: ...

    def predict_values(self, model: LayeredModel) -> np.ndarray: ...


@dataclass(frozen=True)
class DispersionObservation:
    """Observed surface-wave dispersion data with Gaussian uncertainties."""

    periods: ArrayLike
    velocity: ArrayLike
    sigma: ArrayLike
    mode: int = 0
    wave: str = "rayleigh"
    kind: str = "phase"
    algorithm: str = "dunkin"
    dc: float = 0.005
    dt: float = 0.025
    noise_parameter: str | None = None

    def __post_init__(self):
        periods, velocity, sigma = _validate_observation(
            self.periods,
            self.velocity,
            self.sigma,
            value_name="velocity",
        )
        object.__setattr__(self, "periods", periods)
        object.__setattr__(self, "velocity", velocity)
        object.__setattr__(self, "sigma", sigma)

    def request(self) -> DispersionRequest:
        return DispersionRequest(
            periods=self.periods,
            mode=self.mode,
            wave=self.wave,
            kind=self.kind,
            algorithm=self.algorithm,
            dc=self.dc,
            dt=self.dt,
        )

    @property
    def name(self) -> str:
        return "dispersion"

    @property
    def observable_axis(self) -> np.ndarray:
        return self.periods

    @property
    def observed_values(self) -> np.ndarray:
        return self.velocity

    @property
    def sigma_values(self) -> np.ndarray:
        return self.sigma

    def predict_values(self, model: LayeredModel) -> np.ndarray:
        prediction = predict_dispersion(model, self.request())
        _check_periods_match(self.periods, prediction.periods, name="dispersion periods")
        return prediction.velocity

    def evaluate_fit(
        self,
        model: LayeredModel,
        *,
        weight: float = 1.0,
        noise_scale: float = 1.0,
    ) -> ObservableFit:
        predicted = self.predict_values(model)
        return gaussian_observable_fit(
            periods=self.periods,
            observed=self.velocity,
            predicted=predicted,
            sigma=self.sigma,
            weight=weight,
            noise_scale=noise_scale,
        )


@dataclass(frozen=True)
class RayleighHVObservation:
    """Observed Rayleigh-wave HV/ellipticity data with Gaussian uncertainties."""

    periods: ArrayLike
    hv: ArrayLike
    sigma: ArrayLike
    mode: int = 0
    wave: str = "rayleigh"
    algorithm: str = "dunkin"
    dc: float = 0.005
    noise_parameter: str | None = None

    def __post_init__(self):
        periods, hv, sigma = _validate_observation(
            self.periods,
            self.hv,
            self.sigma,
            value_name="hv",
        )
        object.__setattr__(self, "periods", periods)
        object.__setattr__(self, "hv", hv)
        object.__setattr__(self, "sigma", sigma)
        wave = self.wave.lower()
        if wave != "rayleigh":
            raise ValueError("Rayleigh H/V currently supports only wave='rayleigh'.")
        object.__setattr__(self, "wave", wave)

    def request(self) -> RayleighHVRequest:
        return RayleighHVRequest(
            periods=self.periods,
            mode=self.mode,
            algorithm=self.algorithm,
            dc=self.dc,
        )

    @property
    def name(self) -> str:
        return "hv"

    @property
    def observable_axis(self) -> np.ndarray:
        return self.periods

    @property
    def observed_values(self) -> np.ndarray:
        return self.hv

    @property
    def sigma_values(self) -> np.ndarray:
        return self.sigma

    def predict_values(self, model: LayeredModel) -> np.ndarray:
        prediction = predict_hv(model, self.request())
        _check_periods_match(self.periods, prediction.periods, name="HV periods")
        return prediction.hv

    def evaluate_fit(
        self,
        model: LayeredModel,
        *,
        weight: float = 1.0,
        noise_scale: float = 1.0,
    ) -> ObservableFit:
        predicted = self.predict_values(model)
        return gaussian_observable_fit(
            periods=self.periods,
            observed=self.hv,
            predicted=predicted,
            sigma=self.sigma,
            weight=weight,
            noise_scale=noise_scale,
        )


@dataclass(frozen=True)
class DiffuseFieldHVObservation:
    """Observed diffuse-field H/V spectral ratio (HVSR) with Gaussian uncertainties.

    ``hv`` always stores positive linear H/V ratios, while ``sigma`` is the
    one-sigma uncertainty in the configured fitting ``space``:

    - ``"linear"``: residual ``hv_obs - hv_pred`` (matches ``write_hvsr_inv_dat``).
    - ``"ln"``: residual ``ln(hv_obs) - ln(hv_pred)`` (matches ``hv_log_std``).
    - ``"log10"``: residual ``log10(hv_obs) - log10(hv_pred)``.
    """

    periods: ArrayLike
    hv: ArrayLike
    sigma: ArrayLike
    horizontal_definition: str = "sum"
    max_rayleigh_modes: int = 20
    max_love_modes: int = 20
    include_body_waves: bool = True
    solver: str = "auto"
    allow_incomplete: bool = False
    dispersion_step_km_s: float = 0.001
    body_quadrature_rtol: float = 1.0e-6
    space: str = "linear"
    noise_parameter: str | None = None

    def __post_init__(self):
        periods, hv, sigma = _validate_observation(
            self.periods,
            self.hv,
            self.sigma,
            value_name="hv",
        )
        object.__setattr__(self, "periods", periods)
        object.__setattr__(self, "hv", hv)
        object.__setattr__(self, "sigma", sigma)
        space = str(self.space).lower()
        if space not in HV_SPACES:
            raise ValueError(f"space must be one of {HV_SPACES}, got {self.space!r}.")
        if space in {"ln", "log10"} and np.any(hv <= 0):
            raise ValueError(f"hv must be positive when space={space!r}.")
        object.__setattr__(self, "space", space)
        # Validate forward request parameters eagerly and normalize strings.
        req = self.request()
        object.__setattr__(self, "horizontal_definition", req.horizontal_definition)
        object.__setattr__(self, "solver", req.solver)

    def request(self) -> DiffuseFieldHVRequest:
        return DiffuseFieldHVRequest(
            periods=self.periods,
            horizontal_definition=self.horizontal_definition,
            max_rayleigh_modes=self.max_rayleigh_modes,
            max_love_modes=self.max_love_modes,
            include_body_waves=self.include_body_waves,
            solver=self.solver,
            allow_incomplete=self.allow_incomplete,
            dispersion_step_km_s=self.dispersion_step_km_s,
            body_quadrature_rtol=self.body_quadrature_rtol,
        )

    @property
    def name(self) -> str:
        return "hv"

    @property
    def observable_axis(self) -> np.ndarray:
        return self.periods

    @property
    def observed_values(self) -> np.ndarray:
        return self.hv

    @property
    def sigma_values(self) -> np.ndarray:
        return self.sigma

    def predict_values(self, model: LayeredModel) -> np.ndarray:
        prediction = predict_hv(model, self.request())
        _check_periods_match(self.periods, prediction.periods, name="HV periods")
        return prediction.hv

    def evaluate_fit(
        self,
        model: LayeredModel,
        *,
        weight: float = 1.0,
        noise_scale: float = 1.0,
    ) -> ObservableFit:
        predicted = self.predict_values(model)
        observed_hv, predicted_hv = _transform_hv_for_space(
            self.hv,
            predicted,
            space=self.space,
        )
        return gaussian_observable_fit(
            periods=self.periods,
            observed=observed_hv,
            predicted=predicted_hv,
            sigma=self.sigma,
            weight=weight,
            noise_scale=noise_scale,
        )


HVObservation = RayleighHVObservation | DiffuseFieldHVObservation


@dataclass(frozen=True)
class InterfaceTWTTObservation:
    """Observed two-way travel times (s) to a subsurface interface (e.g. sediment-basement).

    Designed for Route B joint inversion: discrete P-wave (``ZZ``) and/or S-wave
    (``EE+NN``) two-way travel times picked from ambient-noise autocorrelations,
    with Gaussian uncertainties ``sigma_s`` and optional hierarchical noise
    scaling ``noise_parameter``.
    """

    phases: tuple[str, ...]
    twtt_s: ArrayLike
    sigma_s: ArrayLike
    interface_index: int = 0
    slowness_s_per_km: float = 0.0
    name: str = "twtt"
    noise_parameter: str | None = None

    def __post_init__(self):
        req = InterfaceTWTTRequest(
            interface_index=self.interface_index,
            phases=self.phases,
            slowness_s_per_km=self.slowness_s_per_km,
        )
        object.__setattr__(self, "phases", req.phases)
        object.__setattr__(self, "interface_index", req.interface_index)
        object.__setattr__(self, "slowness_s_per_km", req.slowness_s_per_km)

        twtt = _as_1d_array(self.twtt_s, name="twtt_s")
        sigma = _as_1d_array(self.sigma_s, name="sigma_s")
        if len(twtt) != len(req.phases) or len(sigma) != len(req.phases):
            raise ValueError("phases, twtt_s, and sigma_s must have the same length.")
        if np.any(twtt <= 0.0):
            raise ValueError("twtt_s must be positive.")
        if np.any(sigma <= 0.0):
            raise ValueError("sigma_s must be positive.")
        if not str(self.name).strip():
            raise ValueError("InterfaceTWTTObservation name must be non-empty.")
        object.__setattr__(self, "twtt_s", twtt)
        object.__setattr__(self, "sigma_s", sigma)
        object.__setattr__(self, "name", str(self.name).strip())

    def request(self) -> InterfaceTWTTRequest:
        return InterfaceTWTTRequest(
            interface_index=self.interface_index,
            phases=self.phases,
            slowness_s_per_km=self.slowness_s_per_km,
        )

    @property
    def observable_axis(self) -> np.ndarray:
        return np.asarray(self.phases, dtype=object)

    @property
    def observed_values(self) -> np.ndarray:
        return self.twtt_s

    @property
    def sigma_values(self) -> np.ndarray:
        return self.sigma_s

    def predict_values(self, model: LayeredModel) -> np.ndarray:
        return predict_interface_twtt(model, self.request()).twtt_s

    def evaluate_fit(
        self,
        model: LayeredModel,
        *,
        weight: float = 1.0,
        noise_scale: float = 1.0,
    ) -> ObservableFit:
        predicted = self.predict_values(model)
        dummy_index = np.arange(1, len(self.phases) + 1, dtype=float)
        fit = gaussian_observable_fit(
            periods=dummy_index,
            observed=self.twtt_s,
            predicted=predicted,
            sigma=self.sigma_s,
            weight=weight,
            noise_scale=noise_scale,
        )
        return ObservableFit(
            n_data=fit.n_data,
            periods=fit.periods,
            observed=fit.observed,
            predicted=fit.predicted,
            sigma=fit.sigma,
            residual=fit.residual,
            normalized_residual=fit.normalized_residual,
            chi2=fit.chi2,
            misfit=fit.misfit,
            rms=fit.rms,
            weighted_chi2=fit.weighted_chi2,
            loglike=fit.loglike,
            weight=fit.weight,
            noise_scale=fit.noise_scale,
            axis=self.observable_axis,
        )


@dataclass(frozen=True)
class ObservableFit:
    """Gaussian misfit details for one observable."""

    n_data: int
    periods: np.ndarray
    observed: np.ndarray
    predicted: np.ndarray
    sigma: np.ndarray
    residual: np.ndarray
    normalized_residual: np.ndarray
    chi2: float
    misfit: float
    rms: float
    weighted_chi2: float
    loglike: float
    weight: float = 1.0
    noise_scale: float = 1.0
    axis: np.ndarray | None = None


@dataclass(frozen=True)
class JointLikelihoodResult:
    """Joint likelihood result across all active observables."""

    loglike: float
    chi2: float
    raw_chi2: float
    misfit: float
    n_data: int
    success: bool
    dispersion: ObservableFit | None = None
    hv: ObservableFit | None = None
    terms: dict[str, ObservableFit] = field(default_factory=dict)
    error: str | None = None


def evaluate_joint_likelihood(
    model: LayeredModel,
    *,
    dispersion: DispersionObservation | None = None,
    hv: HVObservation | None = None,
    dispersion_weight: float = 1.0,
    hv_weight: float = 1.0,
    dispersion_noise_scale: float = 1.0,
    hv_noise_scale: float = 1.0,
    terms: Sequence[LikelihoodTerm] = (),
    weights: Mapping[str, float] | None = None,
    noise_scales: Mapping[str, float] | None = None,
) -> JointLikelihoodResult:
    """Forward model requested observables and compute a joint Gaussian loglike.

    ``*_noise_scale`` (and ``noise_scales[term.name]`` for pluggable ``terms``)
    is the factor ``h`` on the data standard deviations (see the module
    docstring); 1 leaves the likelihood unchanged.
    """
    extra_weights = {} if weights is None else dict(weights)
    extra_scales = {} if noise_scales is None else dict(noise_scales)

    if dispersion is None and hv is None and not terms:
        raise ValueError("At least one observation must be provided.")
    if dispersion_weight < 0 or hv_weight < 0:
        raise ValueError("Likelihood weights must be non-negative.")

    seen_names: set[str] = set()
    if dispersion is not None:
        seen_names.add("dispersion")
    if hv is not None:
        seen_names.add("hv")
    for term in terms:
        if term.name in seen_names:
            raise ValueError(f"Duplicate observable name in joint likelihood: {term.name!r}.")
        seen_names.add(term.name)
        w = float(extra_weights.get(term.name, 1.0))
        if w < 0:
            raise ValueError(f"Likelihood weight for {term.name!r} must be non-negative.")

    try:
        dispersion_fit = None
        hv_fit = None
        term_fits: dict[str, ObservableFit] = {}
        if dispersion is not None and dispersion_weight > 0:
            dispersion_fit = dispersion.evaluate_fit(
                model,
                weight=dispersion_weight,
                noise_scale=dispersion_noise_scale,
            )
            term_fits["dispersion"] = dispersion_fit
        if hv is not None and hv_weight > 0:
            hv_fit = hv.evaluate_fit(
                model,
                weight=hv_weight,
                noise_scale=hv_noise_scale,
            )
            term_fits["hv"] = hv_fit
        for term in terms:
            w = float(extra_weights.get(term.name, 1.0))
            if w > 0:
                h = float(extra_scales.get(term.name, 1.0))
                term_fits[term.name] = term.evaluate_fit(model, weight=w, noise_scale=h)
    except ForwardError as exc:
        return JointLikelihoodResult(
            loglike=-np.inf,
            chi2=np.inf,
            raw_chi2=np.inf,
            misfit=np.inf,
            n_data=0,
            success=False,
            error=str(exc),
        )

    total_loglike = 0.0
    weighted_chi2 = 0.0
    raw_chi2 = 0.0
    n_data = 0
    for fit in term_fits.values():
        total_loglike += fit.loglike
        weighted_chi2 += fit.weighted_chi2
        raw_chi2 += fit.chi2
        n_data += fit.n_data
    joint_misfit = float(np.sqrt(raw_chi2 / n_data)) if n_data > 0 else 0.0

    return JointLikelihoodResult(
        loglike=float(total_loglike),
        chi2=float(weighted_chi2),
        raw_chi2=float(raw_chi2),
        misfit=joint_misfit,
        n_data=n_data,
        success=True,
        dispersion=dispersion_fit,
        hv=hv_fit,
        terms=term_fits,
    )


def gaussian_observable_fit(
    *,
    periods: ArrayLike,
    observed: ArrayLike,
    predicted: ArrayLike,
    sigma: ArrayLike,
    weight: float = 1.0,
    noise_scale: float = 1.0,
) -> ObservableFit:
    """Weighted Gaussian log likelihood for one observable.

    ``chi2`` uses the data ``sigma``; ``weighted_chi2 = weight * chi2 / h^2``
    and ``loglike = -weighted_chi2 / 2 - weight * N ln h`` with ``h =
    noise_scale``.
    """
    periods, observed, sigma = _validate_observation(
        periods,
        observed,
        sigma,
        value_name="observed",
    )
    predicted = _as_1d_array(predicted, name="predicted")
    if len(predicted) != len(observed):
        raise ValueError("predicted must have the same length as observed.")
    if weight < 0:
        raise ValueError("weight must be non-negative.")
    if not np.isfinite(noise_scale) or noise_scale <= 0:
        raise ValueError("noise_scale must be positive and finite.")

    residual = observed - predicted
    normalized = residual / sigma
    chi2 = float(np.sum(normalized**2))
    n_data = len(observed)
    misfit = float(np.sqrt(chi2 / n_data))
    weighted_chi2 = float(weight * chi2 / noise_scale**2)
    loglike = float(-0.5 * weighted_chi2 - weight * n_data * np.log(noise_scale))
    return ObservableFit(
        n_data=n_data,
        periods=periods,
        observed=observed,
        predicted=predicted,
        sigma=sigma,
        residual=residual,
        normalized_residual=normalized,
        chi2=chi2,
        misfit=misfit,
        rms=misfit,
        weighted_chi2=weighted_chi2,
        loglike=loglike,
        weight=float(weight),
        noise_scale=float(noise_scale),
    )


def _validate_observation(
    periods: ArrayLike,
    values: ArrayLike,
    sigma: ArrayLike,
    *,
    value_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    periods = _as_1d_array(periods, name="periods")
    values = _as_1d_array(values, name=value_name)
    sigma = _as_1d_array(sigma, name="sigma")
    if len(periods) != len(values) or len(periods) != len(sigma):
        raise ValueError(f"periods, {value_name}, and sigma must have the same length.")
    if np.any(periods <= 0):
        raise ValueError("periods must be positive.")
    if np.any(sigma <= 0):
        raise ValueError("sigma must be positive.")
    return periods, values, sigma


def _as_1d_array(values: ArrayLike, *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array.")
    if len(array) == 0:
        raise ValueError(f"{name} cannot be empty.")
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _check_periods_match(
    observed: np.ndarray,
    predicted: np.ndarray,
    *,
    name: str,
) -> None:
    if len(observed) != len(predicted) or not np.allclose(observed, predicted):
        raise ForwardError(f"{name} returned by forward solver do not match observations.")


def _transform_hv_for_space(
    observed: np.ndarray,
    predicted: np.ndarray,
    *,
    space: str,
) -> tuple[np.ndarray, np.ndarray]:
    if space == "linear":
        return observed, predicted
    if np.any(predicted <= 0):
        raise ForwardError(f"Predicted HV must be positive when fitting in {space!r} space.")
    if space == "ln":
        return np.log(observed), np.log(predicted)
    if space == "log10":
        return np.log10(observed), np.log10(predicted)
    raise ValueError(f"space must be one of {HV_SPACES}, got {space!r}.")
