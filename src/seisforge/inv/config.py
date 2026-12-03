"""Configuration loading for single-station inversion.

This module turns station YAML files into explicit in-memory dictionaries and
domain observation objects. It owns file-path resolution and observation-file
loading, but it does not run samplers or write inversion outputs.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from seisforge.config_keys import rename_legacy_sections, warn_legacy_sections
from seisforge.inv.config_schema import (
    INV_SECTION_RENAMES,
    prepare_inv_config,
    prepare_obs_config,
    validate_inv_config,
    validate_obs_config,
)
from seisforge.inv.io import (
    load_yaml,
    read_dispersion_dat,
    read_hv_dat,
    read_hv_dat_header_metadata,
)
from seisforge.inv.likelihood import (
    DiffuseFieldHVObservation,
    DispersionObservation,
    HVObservation,
    RayleighHVObservation,
)


InversionKind = Literal["disp", "hv", "disp_hv", "hvsr", "disp_hvsr"]


@dataclass(frozen=True)
class InversionInput:
    """Loaded inversion and observation configuration for one run."""

    kind: InversionKind
    inv_file: Path
    obs_file: Path | None
    inv_config: dict
    obs_config: dict | None
    run_config: dict
    dispersion_file: Path | None = None
    hv_file: Path | None = None


def load_inversion_input(
    *,
    kind: InversionKind,
    inv_file: str | Path,
    obs_file: str | Path | None = None,
    require_observations: bool = True,
) -> InversionInput:
    """Load `inv.yaml` and optional `obs.yaml` for a run.

    Section names are normalized to lowercase (one deprecation warning for
    both files if old names are used) and every key is checked against
    `seisforge.inv.config_schema`; the returned configs use the new names.
    """

    inv_path = Path(inv_file)
    obs_path = None if obs_file is None else Path(obs_file)
    inv_config, used = _load_sections(inv_path)
    obs_config = None
    if obs_path is not None:
        obs_config, obs_used = _load_sections(obs_path)
        used += obs_used
    files = str(inv_path) if obs_path is None else f"{inv_path} and {obs_path}"
    warn_legacy_sections(used, where=files)
    _validate_file(validate_inv_config, inv_config, inv_path)
    if obs_config is not None:
        _validate_file(validate_obs_config, obs_config, obs_path)
    run_config, dispersion_file, hv_file = config_with_observations(
        inv_config,
        obs_config=obs_config,
        obs_base_dir=None if obs_path is None else obs_path.parent,
        kind=kind,
        require_observations=require_observations,
    )
    return InversionInput(
        kind=kind,
        inv_file=inv_path,
        obs_file=obs_path,
        inv_config=inv_config,
        obs_config=obs_config,
        run_config=run_config,
        dispersion_file=dispersion_file,
        hv_file=hv_file,
    )


def config_with_observations(
    inv_config: dict,
    *,
    obs_config: dict | None,
    obs_base_dir: Path | None,
    kind: InversionKind,
    require_observations: bool,
) -> tuple[dict, Path | None, Path | None]:
    """Merge observation metadata, forward settings, and .dat arrays."""

    if kind not in get_args(InversionKind):
        raise ValueError(f"kind must be one of {list(get_args(InversionKind))}, got {kind!r}.")
    run_config = copy.deepcopy(prepare_inv_config(inv_config))
    observation_specs = observation_specs_from_config(obs_config)
    observations = {}
    dispersion_file = None
    hv_file = None

    if kind in {"disp", "disp_hv", "disp_hvsr"}:
        dispersion_spec = observation_specs.get("dispersion", {})
        dispersion_file = _observation_file(dispersion_spec, base_dir=obs_base_dir)
        if dispersion_file is None:
            if require_observations:
                raise ValueError(
                    "observations.dispersion.file is required for dispersion runs."
                )
        else:
            dispersion = copy.deepcopy(dispersion_spec)
            dispersion.pop("file", None)
            dispersion.update(read_dispersion_dat(dispersion_file))
            observations["dispersion"] = dispersion

    if kind in {"hv", "disp_hv"}:
        hv_spec = observation_specs.get("hv", observation_specs.get("rayleigh_hv", {}))
        hv_file = _observation_file(hv_spec, base_dir=obs_base_dir)
        if hv_file is None:
            if require_observations:
                raise ValueError("observations.hv.file is required for H/V runs.")
        else:
            hv = copy.deepcopy(hv_spec)
            hv.pop("file", None)
            hv.update(read_hv_dat(hv_file))
            observations["hv"] = hv

    if kind in {"hvsr", "disp_hvsr"}:
        hvsr_spec = observation_specs.get("hvsr", {})
        hv_file = _observation_file(hvsr_spec, base_dir=obs_base_dir)
        if hv_file is None:
            if require_observations:
                raise ValueError("observations.hvsr.file is required for HVSR runs.")
        else:
            hvsr = copy.deepcopy(hvsr_spec)
            hvsr.pop("file", None)
            header_meta = read_hv_dat_header_metadata(hv_file)
            header_hdef = header_meta.get("horizontal_definition")
            if header_hdef is not None:
                configured_hdef = hvsr.get("horizontal_definition")
                if (
                    configured_hdef is not None
                    and str(configured_hdef).lower() != header_hdef
                ):
                    raise ValueError(
                        f"{hv_file} declares '# horizontal_definition: {header_hdef}', "
                        f"which conflicts with observations.hvsr.horizontal_definition="
                        f"{configured_hdef!r}."
                    )
                hvsr.setdefault("horizontal_definition", header_hdef)
            x_axis = hvsr.get("x_axis", "period_s")
            hvsr.update(read_hv_dat(hv_file, x_axis=x_axis))
            observations["hvsr"] = hvsr

    if observations and require_observations:
        run_config["observations"] = observations
    else:
        run_config.pop("observations", None)
    return run_config, dispersion_file, hv_file


def observation_specs_from_config(obs_config: dict | None) -> dict:
    """Return observation specs with forward settings merged in."""

    if obs_config is None:
        return {}
    obs_config = prepare_obs_config(obs_config)
    observations = copy.deepcopy(obs_config.get("observations", {}))
    forward = copy.deepcopy(obs_config.get("forward", {}))
    for key, settings in forward.items():
        if not isinstance(settings, dict):
            continue
        observation = observations.setdefault(key, {})
        if isinstance(observation, dict):
            observation.update(settings)
    return observations


def observations_from_config(
    config: dict | None,
) -> tuple[DispersionObservation | None, HVObservation | None]:
    """Build domain observation objects from merged observation config."""

    config = config or {}
    dispersion_cfg = config.get("dispersion")
    hv_cfg = config.get("hv", config.get("rayleigh_hv"))
    hvsr_cfg = config.get("hvsr")
    if hv_cfg is not None and hvsr_cfg is not None:
        raise ValueError("observations cannot specify both hv/rayleigh_hv and hvsr in one run.")
    dispersion = (
        dispersion_observation_from_config(dispersion_cfg)
        if dispersion_cfg is not None
        else None
    )
    if hvsr_cfg is not None:
        hv: HVObservation | None = diffuse_field_hv_observation_from_config(hvsr_cfg)
    elif hv_cfg is not None:
        hv = rayleigh_hv_observation_from_config(hv_cfg)
    else:
        hv = None
    return dispersion, hv


def dispersion_observation_from_config(config: dict) -> DispersionObservation:
    return DispersionObservation(
        periods=config["periods"],
        velocity=config.get("velocity", config.get("values")),
        sigma=config["sigma"],
        mode=config.get("mode", 0),
        wave=config.get("wave", "rayleigh"),
        kind=config.get("kind", "phase"),
        algorithm=config.get("algorithm", "dunkin"),
        dc=config.get("dc", 0.005),
        dt=config.get("dt", 0.025),
        noise_parameter=config.get("noise_parameter"),
    )


def rayleigh_hv_observation_from_config(config: dict) -> RayleighHVObservation:
    return RayleighHVObservation(
        periods=config["periods"],
        hv=config.get("hv", config.get("values")),
        sigma=config["sigma"],
        mode=config.get("mode", 0),
        wave=config.get("wave", "rayleigh"),
        algorithm=config.get("algorithm", "dunkin"),
        dc=config.get("dc", 0.005),
        noise_parameter=config.get("noise_parameter"),
    )


def diffuse_field_hv_observation_from_config(config: dict) -> DiffuseFieldHVObservation:
    return DiffuseFieldHVObservation(
        periods=config["periods"],
        hv=config.get("hv", config.get("values")),
        sigma=config["sigma"],
        horizontal_definition=config.get("horizontal_definition", "sum"),
        max_rayleigh_modes=int(config.get("max_rayleigh_modes", 20)),
        max_love_modes=int(config.get("max_love_modes", 20)),
        include_body_waves=bool(config.get("include_body_waves", True)),
        solver=config.get("solver", "auto"),
        allow_incomplete=bool(config.get("allow_incomplete", False)),
        dispersion_step_km_s=float(config.get("dispersion_step_km_s", 0.001)),
        body_quadrature_rtol=float(config.get("body_quadrature_rtol", 1.0e-6)),
        space=config.get("space", "linear"),
        noise_parameter=config.get("noise_parameter"),
    )


def likelihood_weights_from_config(config: dict) -> tuple[float, float]:
    likelihood_cfg = prepare_inv_config(config).get("likelihood", {})
    if likelihood_cfg:
        return (
            float(likelihood_cfg.get("dispersion_weight", 1.0)),
            float(likelihood_cfg.get("hv_weight", 1.0)),
        )
    return 1.0, 1.0


def _load_sections(path: Path) -> tuple[dict, list[tuple[str, str]]]:
    config = load_yaml(path)
    if config is None:
        raise ValueError(f"{path} is empty.")
    return rename_legacy_sections(config, INV_SECTION_RENAMES, where=str(path))


def _validate_file(validate, config: dict, path: Path) -> None:
    try:
        validate(config)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _observation_file(metadata: dict, *, base_dir: Path | None) -> Path | None:
    path = metadata.get("file")
    if path is None:
        return None
    path = Path(path)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path
