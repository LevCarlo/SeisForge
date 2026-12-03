"""I/O helpers for inversion configuration files."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from seisforge.inv.config_schema import prepare_inv_config, validate_model_config
from seisforge.inv.diagnostics import ConvergenceDiagnostics
from seisforge.inv.ensemble import VsEnsemble
from seisforge.inv.forward import (
    DiffuseFieldHVRequest,
    DispersionRequest,
    RayleighHVRequest,
)
from seisforge.inv.model import (
    DiscretizationConfig,
    LayeredVsModel,
    ParameterizedVsModel,
)
from seisforge.inv.model_config import (
    parameterized_model_from_config,
    parameterized_model_to_config,
    scaling_from_config,
)
from seisforge.inv.predictive import JointPredictionEnsemble, ObservablePredictionEnsemble
from seisforge.inv.posterior import ForwardFailureSummary
from seisforge.inv.prior import PriorSampleDiagnostics
from seisforge.inv.samplers import OPTIMAL_RW_SCALE, AdaptationConfig, MCMCResult


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def dump_yaml(data: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False)


def layered_vs_model_from_config(config: dict) -> LayeredVsModel:
    """Build a layered model from a full configuration or its ``model`` section."""
    model_cfg = _model_section(config)
    return LayeredVsModel(
        thickness=model_cfg["thickness_km"],
        vs=model_cfg["vs_km_s"],
        scaling=scaling_from_config(model_cfg.get("scaling")),
    )


def parameterized_vs_model_from_config(config: dict) -> ParameterizedVsModel:
    """Build a literal (unsampled) model from a full configuration or its ``model`` section."""
    return parameterized_model_from_config(_model_section(config))


def parameterized_vs_model_to_config(
    model: ParameterizedVsModel,
    *,
    discretization: DiscretizationConfig | None = None,
) -> dict:
    """Serialize a fixed segmented Vs model to the current YAML schema.

    The result contains literal profile values only. Scalar MCMC priors and
    parameter references are scientific choices that cannot be inferred from a
    concrete model object, so callers should add an ``inversion`` section
    explicitly when preparing an inversion configuration.
    """

    config = {"model": parameterized_model_to_config(model)}
    if discretization is not None:
        config["discretization"] = discretization_to_config(discretization)
    return config


def _model_section(config: dict) -> dict:
    """The ``model`` section of a full configuration, or a bare model section."""
    if any(key in config for key in ("segments", "interfaces", "thickness_km", "vs_km_s")):
        validate_model_config(config)
        return config
    return prepare_inv_config(config)["model"]


def discretization_from_config(config: dict | None) -> DiscretizationConfig:
    config = config or {}
    layers_per_segment = config.get("layers_per_segment")
    if isinstance(layers_per_segment, dict):
        layers_per_segment = {str(k): int(v) for k, v in layers_per_segment.items()}
    elif layers_per_segment is not None:
        layers_per_segment = int(layers_per_segment)
    return DiscretizationConfig(
        dz=config.get("dz", 0.5),
        zmax=config.get("zmax"),
        force_depths=tuple(config.get("force_depths", ())),
        layers_per_segment=layers_per_segment,
        transition_layers=int(config.get("transition_layers", 16)),
        layer_value=str(config.get("layer_value", "midpoint")),
        dz_growth_ratio=float(config.get("dz_growth_ratio", 1.0)),
        dz_max=None if config.get("dz_max") is None else float(config["dz_max"]),
    )


def discretization_attrs(discretization: DiscretizationConfig) -> dict:
    """Layering choices as flat output attributes (units in the names)."""
    return {
        "dz_km": float(discretization.dz),
        "dz_growth_ratio": float(discretization.dz_growth_ratio),
        "dz_max_km": "none" if discretization.dz_max is None else float(discretization.dz_max),
        "zmax_km": "none" if discretization.zmax is None else float(discretization.zmax),
        "layering": "uniform" if discretization.dz_growth_ratio == 1.0 else "graded",
    }


def discretization_to_config(discretization: DiscretizationConfig) -> dict:
    config = {
        "dz": float(discretization.dz),
        "force_depths": [float(depth) for depth in discretization.force_depths],
    }
    if discretization.zmax is not None:
        config["zmax"] = float(discretization.zmax)
    if discretization.layers_per_segment is not None:
        counts = discretization.layers_per_segment
        config["layers_per_segment"] = dict(counts) if isinstance(counts, dict) else int(counts)
    if discretization.transition_layers != 16:
        config["transition_layers"] = int(discretization.transition_layers)
    if discretization.layer_value != "midpoint":
        config["layer_value"] = discretization.layer_value
    if discretization.dz_growth_ratio != 1.0:
        config["dz_growth_ratio"] = float(discretization.dz_growth_ratio)
    if discretization.dz_max is not None:
        config["dz_max"] = float(discretization.dz_max)
    return config


def dispersion_request_from_config(config: dict) -> DispersionRequest:
    return DispersionRequest(
        periods=config["periods"],
        mode=config.get("mode", 0),
        wave=config.get("wave", "rayleigh"),
        kind=config.get("kind", "phase"),
        algorithm=config.get("algorithm", "dunkin"),
        dc=config.get("dc", 0.005),
        dt=config.get("dt", 0.025),
    )


def rayleigh_hv_request_from_config(config: dict) -> RayleighHVRequest:
    return RayleighHVRequest(
        periods=config["periods"],
        mode=config.get("mode", 0),
        algorithm=config.get("algorithm", "dunkin"),
        dc=config.get("dc", 0.005),
    )


def diffuse_field_hv_request_from_config(config: dict) -> DiffuseFieldHVRequest:
    return DiffuseFieldHVRequest(
        periods=config["periods"],
        horizontal_definition=config.get("horizontal_definition", "sum"),
        max_rayleigh_modes=int(config.get("max_rayleigh_modes", 20)),
        max_love_modes=int(config.get("max_love_modes", 20)),
        include_body_waves=bool(config.get("include_body_waves", True)),
        solver=config.get("solver", "auto"),
        allow_incomplete=bool(config.get("allow_incomplete", False)),
        dispersion_step_km_s=float(config.get("dispersion_step_km_s", 0.001)),
        body_quadrature_rtol=float(config.get("body_quadrature_rtol", 1.0e-6)),
    )


def read_three_column_dat(path: str | Path, *, value_name: str) -> dict[str, np.ndarray]:
    """Read period, observed value, and one-sigma uncertainty columns."""

    path = Path(path)
    try:
        data = np.loadtxt(path, comments="#", dtype=float)
    except OSError as exc:
        raise FileNotFoundError(f"Could not read observation file: {path}") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid three-column observation file: {path}") from exc

    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"{path} must contain exactly three columns.")
    if len(data) == 0:
        raise ValueError(f"{path} contains no data.")
    if np.any(~np.isfinite(data)):
        raise ValueError(f"{path} contains non-finite values.")

    periods = data[:, 0]
    sigma = data[:, 2]
    if np.any(periods <= 0):
        raise ValueError(f"{path} periods must be positive.")
    if np.any(sigma <= 0):
        raise ValueError(f"{path} uncertainties must be positive.")

    order = np.argsort(periods)
    return {
        "periods": periods[order],
        value_name: data[:, 1][order],
        "sigma": sigma[order],
    }


def read_dispersion_dat(path: str | Path) -> dict[str, np.ndarray]:
    """Read period, phase/group velocity, and uncertainty columns."""

    return read_three_column_dat(path, value_name="velocity")


def read_hv_dat(
    path: str | Path,
    *,
    x_axis: str = "period_s",
) -> dict[str, np.ndarray]:
    """Read period (or frequency), H/V, and uncertainty columns.

    When ``x_axis='frequency_hz'``, the first column is interpreted as
    frequency in Hz, converted to period ``1 / f`` in seconds, and sorted in
    ascending period order.
    """
    axis = str(x_axis).lower()
    if axis not in {"period_s", "frequency_hz"}:
        raise ValueError(f"x_axis must be 'period_s' or 'frequency_hz', got {x_axis!r}.")
    data = read_three_column_dat(path, value_name="hv")
    if axis == "period_s":
        return data
    periods = 1.0 / data["periods"]
    order = np.argsort(periods)
    return {
        "periods": periods[order],
        "hv": data["hv"][order],
        "sigma": data["sigma"][order],
    }


def read_hv_dat_header_metadata(path: str | Path) -> dict[str, str]:
    """Parse key-value metadata from leading ``#`` comments in an H/V ``.dat`` file.

    Currently recognizes ``# horizontal_definition: sum|mean`` (as written by
    ``seisforge.hvsr.measure.io.write_hvsr_inv_dat``).
    """
    path = Path(path)
    metadata: dict[str, str] = {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            for line in file:
                stripped = line.strip()
                if not stripped:
                    continue
                if not stripped.startswith("#"):
                    break
                body = stripped[1:].strip()
                if ":" not in body:
                    continue
                key, value = body.split(":", 1)
                key = key.strip().lower()
                value = value.strip().lower()
                if key == "horizontal_definition" and value:
                    metadata["horizontal_definition"] = value
    except OSError as exc:
        raise FileNotFoundError(f"Could not read observation file: {path}") from exc
    return metadata


def mcmc_result_to_xarray(
    result: MCMCResult,
    *,
    parameter_names: Sequence[str],
    prior_diagnostics: PriorSampleDiagnostics | None = None,
    log_likelihood: np.ndarray | None = None,
    convergence: ConvergenceDiagnostics | None = None,
    forward_failures: ForwardFailureSummary | None = None,
    attrs: dict | None = None,
) -> xr.Dataset:
    """Convert MCMC samples and diagnostics to an xarray dataset.

    ``forward_failures`` adds per-chain ``forward_attempts``,
    ``forward_failures`` and ``forward_failure_rate`` (and ``*_cold`` for the
    ``T = 1`` replica when tempering); prior-only runs have no forward solver
    and pass None, so these variables are absent.
    """

    parameter_names = tuple(parameter_names)
    if result.samples.shape[-1] != len(parameter_names):
        raise ValueError("parameter_names length must match sample parameter dimension.")

    dataset = xr.Dataset(
        data_vars={
            "theta": (("chain", "draw", "parameter"), result.samples),
            "log_prob": (("chain", "draw"), result.log_prob),
            "accepted": (("chain", "step"), result.accepted.astype(np.int8)),
            "acceptance_rate": (("chain",), result.acceptance_rates),
            "initial_theta": (
                ("chain", "parameter"),
                np.stack([chain.initial_theta for chain in result.chains]),
            ),
            "final_theta": (
                ("chain", "parameter"),
                np.stack([chain.final_theta for chain in result.chains]),
            ),
            "initial_log_prob": (
                ("chain",),
                np.array([chain.initial_log_prob for chain in result.chains]),
            ),
            "final_log_prob": (
                ("chain",),
                np.array([chain.final_log_prob for chain in result.chains]),
            ),
        },
        coords={
            "chain": np.arange(result.samples.shape[0]),
            "draw": np.arange(result.samples.shape[1]),
            "parameter": list(parameter_names),
            "step": np.arange(result.accepted.shape[1]),
        },
        attrs=_attrs(attrs),
    )
    dataset.attrs.update(
        {
            "n_steps": int(result.config.n_steps),
            "burn_in": int(result.config.burn_in),
            "thin": int(result.config.thin),
            "mean_acceptance_rate": float(result.mean_acceptance_rate),
        }
    )
    sample_dims = ("chain", "draw")
    if prior_diagnostics is not None:
        _add_prior_diagnostics(dataset, prior_diagnostics, sample_dims=sample_dims)
    if log_likelihood is not None:
        log_likelihood = np.asarray(log_likelihood, dtype=float)
        if log_likelihood.shape != result.log_prob.shape:
            raise ValueError("log_likelihood must match result.log_prob shape.")
        dataset["log_likelihood"] = (sample_dims, log_likelihood)
    swap = [chain.swap_acceptance for chain in result.chains]
    if result.config.temperatures is not None and all(s is not None for s in swap):
        dataset["swap_acceptance"] = (("chain", "temperature_pair"), np.stack(swap))
        dataset.attrs["temperatures"] = ", ".join(f"{t:.6g}" for t in result.config.temperatures)
        dataset.attrs["swap_interval"] = int(result.config.swap_interval)
    covariances = [chain.proposal_covariance for chain in result.chains]
    if result.config.adaptation is not None and all(c is not None for c in covariances):
        dataset = _add_adaptation(dataset, result.config, np.stack(covariances), parameter_names)
    if forward_failures is not None:
        _add_forward_failures(dataset, forward_failures)
    if convergence is not None:
        dataset["split_rhat"] = (("parameter",), convergence.rhat)
        dataset["effective_sample_size"] = (("parameter",), convergence.ess)
        dataset.attrs.update(
            {
                "max_split_rhat": convergence.max_rhat,
                "min_effective_sample_size": convergence.min_ess,
                "lagging_chains": ", ".join(str(c) for c in convergence.lagging_chains),
            }
        )
    return dataset


def _add_adaptation(dataset: xr.Dataset, config, covariances: np.ndarray, parameter_names) -> xr.Dataset:
    """Frozen adaptive proposal covariances (chain, replica, d, d) and the settings."""
    adaptation = config.adaptation
    dataset = dataset.assign_coords(parameter_column=list(parameter_names))
    matrix_dims = ("parameter", "parameter_column")
    dataset["proposal_covariance"] = (("chain", *matrix_dims), covariances[:, 0])
    dataset["proposal_covariance"].attrs["description"] = (
        "frozen adaptive proposal covariance of the T = 1 chain, in parameter units squared"
    )
    if config.temperatures is not None:
        dataset = dataset.assign_coords(temperature=list(config.temperatures))
        dataset["proposal_covariance_tempered"] = (("chain", "temperature", *matrix_dims), covariances)
    dataset.attrs.update(adaptation_attrs(adaptation, burn_in=config.burn_in, n_parameters=len(parameter_names)))
    return dataset


def adaptation_attrs(adaptation: AdaptationConfig | None, *, burn_in: int, n_parameters: int) -> dict:
    """Attributes describing ``sampler.adaptation`` (``adaptation: none`` when off)."""
    if adaptation is None:
        return {"adaptation": "none"}
    return {
        "adaptation": "adaptive Metropolis during burn-in, frozen after (Haario et al. 2001)",
        "adaptation_initial_diagonal_steps": int(adaptation.initial_diagonal_steps),
        "adaptation_update_interval_steps": int(adaptation.update_interval_steps),
        "adaptation_regularization_fraction": float(adaptation.regularization_fraction),
        "adaptation_discard_early_history_fraction": float(adaptation.discard_early_history_fraction),
        "adaptation_scale_factor": float(OPTIMAL_RW_SCALE**2 / n_parameters),
        "adaptation_last_update_step": int(adaptation.update_steps(burn_in)[-1]),
    }


def _add_forward_failures(dataset: xr.Dataset, summary: ForwardFailureSummary) -> None:
    scope = (
        "summed over all temperature replicas of the chain"
        if summary.n_replicas > 1
        else "of the chain"
    )
    definition = (
        "evaluations inside the hard prior support (forward solver run): "
        "the starting point and every such proposal"
    )
    variables = {
        "forward_attempts": (summary.attempts, f"Forward attempts {scope}: {definition}."),
        "forward_failures": (
            summary.failures,
            f"Forward attempts {scope} whose forward solver failed (log likelihood -inf, proposal rejected).",
        ),
        "forward_failure_rate": (summary.failure_rate, "forward_failures / forward_attempts (0 without attempts)."),
    }
    if summary.n_replicas > 1:
        variables |= {
            "forward_attempts_cold": (summary.attempts_cold, f"Forward attempts of the T = 1 replica: {definition}."),
            "forward_failures_cold": (summary.failures_cold, "Forward failures of the T = 1 replica."),
            "forward_failure_rate_cold": (
                summary.failure_rate_cold,
                "forward_failures_cold / forward_attempts_cold (0 without attempts).",
            ),
        }
    for name, (values, description) in variables.items():
        dataset[name] = (("chain",), np.asarray(values))
        dataset[name].attrs["description"] = description
    common = summary.most_common_errors(2)
    dataset.attrs["forward_failure_top_errors"] = "; ".join(
        f"{message} (x{count})" for message, count in common
    ) or "none"


def _add_prior_diagnostics(
    dataset: xr.Dataset,
    diagnostics: PriorSampleDiagnostics,
    *,
    sample_dims: tuple[str, str],
) -> None:
    expected_shape = tuple(dataset.sizes[dim] for dim in sample_dims)
    values = {
        "log_prior": diagnostics.log_prior,
        "log_parameter_prior": diagnostics.parameter_log_prior,
        "log_physical_hard_prior": diagnostics.physical_log_prior,
        "log_soft_prior": diagnostics.soft_log_prior,
        **diagnostics.soft_diagnostics,
    }
    for name, value in values.items():
        value = np.asarray(value, dtype=float)
        if value.shape != expected_shape:
            raise ValueError(f"{name} must match retained MCMC sample dimensions.")
        dataset[name] = (sample_dims, value)


def vs_ensemble_to_xarray(
    ensemble: VsEnsemble,
    *,
    attrs: dict | None = None,
) -> xr.Dataset:
    """Convert a Vs(z) ensemble and depth-wise summaries to xarray."""

    dataset = ensemble.to_xarray(name="vs")
    q01, q05, q16, q50, q84, q95, q99 = ensemble.quantile(
        [0.01, 0.05, 0.16, 0.50, 0.84, 0.95, 0.99]
    )
    dataset["mean"] = (("depth",), ensemble.mean)
    dataset["std"] = (("depth",), ensemble.std)
    dataset["minimum"] = (("depth",), ensemble.minimum)
    dataset["maximum"] = (("depth",), ensemble.maximum)
    dataset["p01"] = (("depth",), q01)
    dataset["p05"] = (("depth",), q05)
    dataset["p16"] = (("depth",), q16)
    dataset["median"] = (("depth",), q50)
    dataset["p84"] = (("depth",), q84)
    dataset["p95"] = (("depth",), q95)
    dataset["p99"] = (("depth",), q99)
    if ensemble.best_vs is not None:
        dataset["best_vs"] = (("depth",), ensemble.best_vs)
    dataset.attrs.update(_attrs(attrs))
    return dataset


def prediction_ensemble_to_xarray(
    prediction: JointPredictionEnsemble,
    *,
    attrs: dict | None = None,
) -> xr.Dataset:
    """Convert posterior predictive dispersion/HV ensembles to xarray."""

    data_vars = {}
    coords = {}
    if prediction.dispersion is not None:
        _add_observable(
            data_vars,
            coords,
            prediction.dispersion,
            prefix="dispersion",
            value_name="velocity",
        )
    if prediction.hv is not None:
        _add_observable(
            data_vars,
            coords,
            prediction.hv,
            prefix="hv",
            value_name="hv",
        )
    if prediction.log_prob is not None:
        data_vars["log_prob"] = (
            _sample_dims(prediction.log_prob.shape),
            prediction.log_prob,
        )
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=_attrs(attrs))


def _add_observable(
    data_vars: dict,
    coords: dict,
    observable: ObservablePredictionEnsemble,
    *,
    prefix: str,
    value_name: str,
) -> None:
    sample_dims = _sample_dims(observable.predicted.shape[:-1])
    period_dim = f"{prefix}_period"
    coords[period_dim] = observable.periods
    dims = sample_dims + (period_dim,)
    data_vars[f"{prefix}_predicted_{value_name}"] = (dims, observable.predicted)
    data_vars[f"{prefix}_mean"] = ((period_dim,), observable.mean)
    data_vars[f"{prefix}_median"] = ((period_dim,), observable.median)
    q05, q16, q84, q95 = observable.quantile([0.05, 0.16, 0.84, 0.95])
    data_vars[f"{prefix}_p05"] = ((period_dim,), q05)
    data_vars[f"{prefix}_p16"] = ((period_dim,), q16)
    data_vars[f"{prefix}_p84"] = ((period_dim,), q84)
    data_vars[f"{prefix}_p95"] = ((period_dim,), q95)
    if observable.observed is not None:
        data_vars[f"{prefix}_observed_{value_name}"] = (
            (period_dim,),
            observable.observed,
        )
    if observable.sigma is not None:
        data_vars[f"{prefix}_sigma"] = ((period_dim,), observable.sigma)


def _sample_dims(shape: tuple[int, ...]) -> tuple[str, ...]:
    if len(shape) == 1:
        return ("draw",)
    if len(shape) == 2:
        return ("chain", "draw")
    return tuple(f"sample_dim_{i}" for i in range(len(shape)))


def _attrs(attrs: dict | None) -> dict:
    if attrs is None:
        return {}
    output = {}
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, np.integer, np.floating)):
            output[key] = value
        else:
            output[key] = str(value)
    return output
