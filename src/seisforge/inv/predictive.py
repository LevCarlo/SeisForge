"""Posterior predictive ensembles for inversion observables.

Every observable the target holds gets an ensemble, including one with
likelihood weight 0: it is not fitted, so the likelihood carries no
prediction for it, and its values come from a separate forward call on the
same layered model (a held-out check of the posterior).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from seisforge.inv.forward import ForwardError
from seisforge.inv.posterior import JointInversionTarget
from seisforge.inv.samplers import MCMCResult


@dataclass(frozen=True)
class ObservablePredictionEnsemble:
    periods: np.ndarray
    predicted: np.ndarray
    observed: np.ndarray | None = None
    sigma: np.ndarray | None = None
    axis: np.ndarray | None = None

    @property
    def mean(self) -> np.ndarray:
        return np.nanmean(self._flat(), axis=0)

    @property
    def median(self) -> np.ndarray:
        return self.quantile(0.50)

    @property
    def p16(self) -> np.ndarray:
        return self.quantile(0.16)

    @property
    def p84(self) -> np.ndarray:
        return self.quantile(0.84)

    def quantile(self, q) -> np.ndarray:
        return np.nanquantile(self._flat(), q, axis=0)

    def _flat(self) -> np.ndarray:
        return self.predicted.reshape((-1, self.predicted.shape[-1]))


@dataclass(frozen=True)
class JointPredictionEnsemble:
    dispersion: ObservablePredictionEnsemble | None = None
    hv: ObservablePredictionEnsemble | None = None
    extra: dict[str, ObservablePredictionEnsemble] = field(default_factory=dict)
    log_prob: np.ndarray | None = None


def extract_prediction_ensemble_from_result(
    result: MCMCResult,
    *,
    target: JointInversionTarget,
    fill_invalid: bool = False,
) -> JointPredictionEnsemble:
    """Forward model every sampled theta and collect phase/HV predictions."""

    return extract_prediction_ensemble(
        result.samples,
        target=target,
        log_prob=result.log_prob,
        fill_invalid=fill_invalid,
    )


def extract_prediction_ensemble(
    samples,
    *,
    target: JointInversionTarget,
    log_prob=None,
    fill_invalid: bool = False,
) -> JointPredictionEnsemble:
    samples = np.asarray(samples, dtype=float)
    if samples.ndim < 2:
        raise ValueError("samples must have at least sample and parameter dimensions.")
    sample_shape = samples.shape[:-1]
    flat_samples = samples.reshape((-1, samples.shape[-1]))

    all_obs = target.all_observations()
    buffers = {
        label: np.empty(sample_shape + (len(obs.observed_values),), dtype=float)
        for label, obs, _ in all_obs
    }
    flat_buffers = {
        label: arr.reshape((-1, arr.shape[-1]))
        for label, arr in buffers.items()
    }

    for i, theta in enumerate(flat_samples):
        detail = target.evaluate(theta)
        if not detail.success:
            if not fill_invalid:
                raise ValueError(f"Target evaluation failed for sample {i}: {detail.error}")
            for flat_arr in flat_buffers.values():
                flat_arr[i] = np.nan
            continue
        try:
            for label, obs, _ in all_obs:
                flat_buffers[label][i] = _predicted(detail, label, obs)
        except ForwardError as exc:
            if not fill_invalid:
                raise ValueError(f"Forward prediction failed for sample {i}: {exc}") from exc
            for flat_arr in flat_buffers.values():
                flat_arr[i] = np.nan

    ensembles = {
        label: _observable_ensemble(obs, buffers[label])
        for label, obs, _ in all_obs
    }
    extra = {
        label: ens
        for label, ens in ensembles.items()
        if label not in {"dispersion", "hv"}
    }
    return JointPredictionEnsemble(
        dispersion=ensembles.get("dispersion"),
        hv=ensembles.get("hv"),
        extra=extra,
        log_prob=None if log_prob is None else np.asarray(log_prob, dtype=float),
    )


def _predicted(detail, label: str, observation) -> np.ndarray:
    """Prediction from the likelihood fit, or a forward call when not fitted."""
    fit = detail.likelihood.terms.get(label) if detail.likelihood is not None else None
    if fit is not None:
        space = getattr(observation, "space", "linear")
        if space == "ln":
            return np.exp(fit.predicted)
        if space == "log10":
            return np.power(10.0, fit.predicted)
        return fit.predicted
    return observation.predict_values(detail.prior.layered_model)


def _observable_ensemble(observation, predicted):
    if observation is None:
        return None
    axis = observation.observable_axis
    periods = getattr(observation, "periods", np.arange(1, len(axis) + 1, dtype=float))
    return ObservablePredictionEnsemble(
        periods=periods,
        predicted=predicted,
        observed=observation.observed_values,
        sigma=observation.sigma_values,
        axis=axis,
    )
