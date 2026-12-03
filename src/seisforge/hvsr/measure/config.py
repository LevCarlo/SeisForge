"""Validated configuration dataclasses and YAML loader for HVSR measurement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from seisforge.hvsr.models import HorizontalDefinition

__all__ = [
    "HVSRInputConfig",
    "HVSRMeasureConfig",
    "HVSROutputConfig",
    "HVSRProcessingConfig",
    "HVSRRunConfig",
    "load_hvsr_measure_config",
]

_VALID_METHODS = ("traditional", "diffuse_field")
_VALID_DETRENDS = ("linear", "constant", "none")
_VALID_AGGREGATIONS = ("daily", "window")
_VALID_RESPONSE_STATES = ("velocity", "displacement", "acceleration", "gain_only", "raw")
_DEFAULT_COMPONENT_SETS: tuple[tuple[str, str, str], ...] = (
    ("N", "E", "Z"),
    ("1", "2", "Z"),
)


def _as_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _as_optional_pair(
    value: Sequence[Any] | None,
    *,
    name: str,
) -> tuple[float | None, float | None]:
    if value is None:
        return (None, None)
    if len(value) != 2:
        raise ValueError(f"{name} must be a 2-element sequence [low_hz, high_hz].")
    low = _as_optional_float(value[0])
    high = _as_optional_float(value[1])
    if low is not None and low <= 0.0:
        raise ValueError(f"{name}[0] must be > 0, got {low}.")
    if high is not None and high <= 0.0:
        raise ValueError(f"{name}[1] must be > 0, got {high}.")
    if low is not None and high is not None and low >= high:
        raise ValueError(f"{name} requires low < high, got ({low}, {high}).")
    return (low, high)


def _parse_component_sets(raw: Any) -> tuple[tuple[str, str, str], ...]:
    if raw is None:
        return _DEFAULT_COMPONENT_SETS
    sets: list[tuple[str, str, str]] = []
    for entry in raw:
        if len(entry) != 3:
            raise ValueError(
                f"Each entry in component_sets must have 3 component codes (NS, EW, VT), got {entry!r}."
            )
        ns, ew, vt = (str(c).strip().upper() for c in entry)
        if not (ns and ew and vt) or len({ns, ew, vt}) != 3:
            raise ValueError(
                f"component_sets entry must contain three distinct non-empty codes, got {entry!r}."
            )
        sets.append((ns, ew, vt))
    if not sets:
        raise ValueError("component_sets must not be empty.")
    return tuple(sets)


@dataclass(frozen=True)
class HVSRInputConfig:
    """SDS input data configuration for 3-component HVSR measurement."""

    sds_root: Path
    station_table: Path
    sampling_rate_hz: float
    response_state: str = "velocity"
    valid_passband_hz: tuple[float, float] | None = None
    component_sets: tuple[tuple[str, str, str], ...] = _DEFAULT_COMPONENT_SETS
    grid_tolerance_samples: float = 1e-3
    gap_guard_s: float = 2.0
    min_contiguous_s: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sds_root", Path(self.sds_root))
        object.__setattr__(self, "station_table", Path(self.station_table))
        fs = float(self.sampling_rate_hz)
        if fs <= 0.0:
            raise ValueError(f"sampling_rate_hz must be > 0, got {fs}.")
        object.__setattr__(self, "sampling_rate_hz", fs)

        resp = str(self.response_state).strip()
        if resp not in _VALID_RESPONSE_STATES:
            raise ValueError(
                f"response_state must be one of {_VALID_RESPONSE_STATES}, got {resp!r}."
            )
        object.__setattr__(self, "response_state", resp)

        if self.valid_passband_hz is not None:
            if len(self.valid_passband_hz) != 2:
                raise ValueError("valid_passband_hz must be [f_min_hz, f_max_hz].")
            f_lo, f_hi = float(self.valid_passband_hz[0]), float(self.valid_passband_hz[1])
            if not (0.0 < f_lo < f_hi <= 0.5 * fs):
                raise ValueError(
                    f"valid_passband_hz must satisfy 0 < f_lo < f_hi <= fs/2 ({0.5 * fs} Hz), "
                    f"got ({f_lo}, {f_hi})."
                )
            object.__setattr__(self, "valid_passband_hz", (f_lo, f_hi))

        object.__setattr__(self, "component_sets", _parse_component_sets(self.component_sets))

        tol = float(self.grid_tolerance_samples)
        if tol < 0.0:
            raise ValueError(f"grid_tolerance_samples must be >= 0, got {tol}.")
        object.__setattr__(self, "grid_tolerance_samples", tol)

        guard = float(self.gap_guard_s)
        if guard < 0.0:
            raise ValueError(f"gap_guard_s must be >= 0, got {guard}.")
        object.__setattr__(self, "gap_guard_s", guard)

        if self.min_contiguous_s is not None:
            mc = float(self.min_contiguous_s)
            if mc <= 0.0:
                raise ValueError(f"min_contiguous_s must be > 0, got {mc}.")
            object.__setattr__(self, "min_contiguous_s", mc)


@dataclass(frozen=True)
class HVSRProcessingConfig:
    """Processing, window QC, and multi-day aggregation settings for ``hvsrpy``."""

    method: str = "traditional"
    horizontal_definition: HorizontalDefinition = HorizontalDefinition.SUM
    window_length_s: float = 60.0
    detrend: str = "linear"
    filter_corner_hz: tuple[float | None, float | None] = (None, None)
    taper_type: str = "tukey"
    taper_width: float = 0.1
    smoothing_operator: str = "konno_and_ohmachi"
    smoothing_bandwidth: float = 40.0
    freq_min_hz: float = 0.2
    freq_max_hz: float = 20.0
    n_frequencies: int = 200
    sta_lta_enabled: bool = True
    sta_s: float = 1.0
    lta_s: float = 30.0
    min_sta_lta_ratio: float = 0.2
    max_sta_lta_ratio: float = 2.5
    fdwra_enabled: bool = True
    fdwra_n: float = 2.0
    fdwra_max_iterations: int = 50
    fdwra_search_range_hz: tuple[float | None, float | None] = (None, None)
    aggregation: str = "daily"
    min_windows_per_day: int = 10
    sigma_floor: float = 0.0

    def __post_init__(self) -> None:
        method = str(self.method).strip().lower()
        if method not in _VALID_METHODS:
            raise ValueError(f"method must be one of {_VALID_METHODS}, got {method!r}.")
        object.__setattr__(self, "method", method)

        hdef = HorizontalDefinition(self.horizontal_definition)
        object.__setattr__(self, "horizontal_definition", hdef)

        win = float(self.window_length_s)
        if win <= 0.0:
            raise ValueError(f"window_length_s must be > 0, got {win}.")
        object.__setattr__(self, "window_length_s", win)

        detrend = str(self.detrend).strip().lower()
        if detrend not in _VALID_DETRENDS:
            raise ValueError(f"detrend must be one of {_VALID_DETRENDS}, got {detrend!r}.")
        object.__setattr__(self, "detrend", detrend)

        object.__setattr__(
            self,
            "filter_corner_hz",
            _as_optional_pair(self.filter_corner_hz, name="filter_corner_hz"),
        )

        taper_w = float(self.taper_width)
        if not (0.0 <= taper_w <= 1.0):
            raise ValueError(f"taper_width must be in [0, 1], got {taper_w}.")
        object.__setattr__(self, "taper_width", taper_w)

        bw = float(self.smoothing_bandwidth)
        if bw <= 0.0:
            raise ValueError(f"smoothing_bandwidth must be > 0, got {bw}.")
        object.__setattr__(self, "smoothing_bandwidth", bw)

        f_min = float(self.freq_min_hz)
        f_max = float(self.freq_max_hz)
        if not (0.0 < f_min < f_max):
            raise ValueError(f"Require 0 < freq_min_hz < freq_max_hz, got ({f_min}, {f_max}).")
        object.__setattr__(self, "freq_min_hz", f_min)
        object.__setattr__(self, "freq_max_hz", f_max)

        n_freq = int(self.n_frequencies)
        if n_freq < 2:
            raise ValueError(f"n_frequencies must be >= 2, got {n_freq}.")
        object.__setattr__(self, "n_frequencies", n_freq)

        sta_s = float(self.sta_s)
        lta_s = float(self.lta_s)
        if sta_s <= 0.0 or lta_s <= sta_s:
            raise ValueError(f"Require 0 < sta_s < lta_s, got ({sta_s}, {lta_s}).")
        object.__setattr__(self, "sta_s", sta_s)
        object.__setattr__(self, "lta_s", lta_s)

        min_r = float(self.min_sta_lta_ratio)
        max_r = float(self.max_sta_lta_ratio)
        if not (0.0 <= min_r < max_r):
            raise ValueError(
                f"Require 0 <= min_sta_lta_ratio < max_sta_lta_ratio, got ({min_r}, {max_r})."
            )
        object.__setattr__(self, "min_sta_lta_ratio", min_r)
        object.__setattr__(self, "max_sta_lta_ratio", max_r)

        fdwra_n = float(self.fdwra_n)
        if fdwra_n <= 0.0:
            raise ValueError(f"fdwra_n must be > 0, got {fdwra_n}.")
        object.__setattr__(self, "fdwra_n", fdwra_n)

        fdwra_iter = int(self.fdwra_max_iterations)
        if fdwra_iter < 1:
            raise ValueError(f"fdwra_max_iterations must be >= 1, got {fdwra_iter}.")
        object.__setattr__(self, "fdwra_max_iterations", fdwra_iter)

        object.__setattr__(
            self,
            "fdwra_search_range_hz",
            _as_optional_pair(self.fdwra_search_range_hz, name="fdwra_search_range_hz"),
        )

        agg = str(self.aggregation).strip().lower()
        if agg not in _VALID_AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {_VALID_AGGREGATIONS}, got {agg!r}.")
        if method == "diffuse_field" and agg == "window":
            raise ValueError(
                "aggregation='window' requires per-window HVSR curves and is only supported "
                "for method='traditional'; use aggregation='daily' with method='diffuse_field'."
            )
        object.__setattr__(self, "aggregation", agg)

        min_win = int(self.min_windows_per_day)
        if min_win < 1:
            raise ValueError(f"min_windows_per_day must be >= 1, got {min_win}.")
        object.__setattr__(self, "min_windows_per_day", min_win)

        sf = float(self.sigma_floor)
        if sf < 0.0:
            raise ValueError(f"sigma_floor must be >= 0, got {sf}.")
        object.__setattr__(self, "sigma_floor", sf)


@dataclass(frozen=True)
class HVSROutputConfig:
    """Output directory and export options."""

    dir: Path
    overwrite: bool = False
    export_inv_dat: bool = True
    dat_freq_min_hz: float | None = None
    dat_freq_max_hz: float | None = None
    compression_level: int = 4

    def __post_init__(self) -> None:
        object.__setattr__(self, "dir", Path(self.dir))
        object.__setattr__(self, "overwrite", bool(self.overwrite))
        object.__setattr__(self, "export_inv_dat", bool(self.export_inv_dat))
        f_lo = _as_optional_float(self.dat_freq_min_hz)
        f_hi = _as_optional_float(self.dat_freq_max_hz)
        if f_lo is not None and f_lo <= 0.0:
            raise ValueError(f"dat_freq_min_hz must be > 0, got {f_lo}.")
        if f_hi is not None and f_hi <= 0.0:
            raise ValueError(f"dat_freq_max_hz must be > 0, got {f_hi}.")
        if f_lo is not None and f_hi is not None and f_lo >= f_hi:
            raise ValueError(f"dat_freq_min_hz must be < dat_freq_max_hz, got ({f_lo}, {f_hi}).")
        object.__setattr__(self, "dat_freq_min_hz", f_lo)
        object.__setattr__(self, "dat_freq_max_hz", f_hi)

        comp = int(self.compression_level)
        if not (0 <= comp <= 9):
            raise ValueError(f"compression_level must be in [0, 9], got {comp}.")
        object.__setattr__(self, "compression_level", comp)


@dataclass(frozen=True)
class HVSRRunConfig:
    """Date range, station subset, and parallelism settings."""

    start_date: str
    end_date: str
    stations: tuple[str, ...] | None = None
    max_workers: int = 1

    def __post_init__(self) -> None:
        d0 = date.fromisoformat(str(self.start_date))
        d1 = date.fromisoformat(str(self.end_date))
        if d1 < d0:
            raise ValueError(f"end_date ({d1}) must be >= start_date ({d0}).")
        object.__setattr__(self, "start_date", d0.isoformat())
        object.__setattr__(self, "end_date", d1.isoformat())

        if self.stations is not None:
            parsed = tuple(str(s).strip() for s in self.stations if str(s).strip())
            object.__setattr__(self, "stations", parsed or None)

        workers = int(self.max_workers)
        if workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {workers}.")
        object.__setattr__(self, "max_workers", workers)

    def date_list(self) -> tuple[str, ...]:
        """Inclusive sequence of UTC date strings ``YYYY-MM-DD``."""
        d0 = date.fromisoformat(self.start_date)
        d1 = date.fromisoformat(self.end_date)
        n_days = (d1 - d0).days + 1
        return tuple((d0 + timedelta(days=i)).isoformat() for i in range(n_days))


@dataclass(frozen=True)
class HVSRMeasureConfig:
    """Top-level configuration for SDS-to-``hvsrpy`` HVSR measurement."""

    input: HVSRInputConfig
    processing: HVSRProcessingConfig
    output: HVSROutputConfig
    run: HVSRRunConfig
    source_path: Path | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        nyquist_hz = 0.5 * self.input.sampling_rate_hz
        if self.processing.freq_max_hz > nyquist_hz:
            raise ValueError(
                f"processing.freq_max_hz ({self.processing.freq_max_hz} Hz) exceeds Nyquist "
                f"({nyquist_hz} Hz for sampling_rate_hz={self.input.sampling_rate_hz} Hz)."
            )
        f_lo, f_hi = self.processing.filter_corner_hz
        if f_hi is not None and f_hi >= nyquist_hz:
            raise ValueError(
                f"processing.filter_corner_hz upper corner ({f_hi} Hz) must be < Nyquist "
                f"({nyquist_hz} Hz)."
            )
        if f_lo is not None and f_lo >= nyquist_hz:
            raise ValueError(
                f"processing.filter_corner_hz lower corner ({f_lo} Hz) must be < Nyquist "
                f"({nyquist_hz} Hz)."
            )
        if self.processing.sta_lta_enabled and self.processing.lta_s > self.processing.window_length_s:
            raise ValueError(
                f"processing.lta_s ({self.processing.lta_s} s) must be <= "
                f"processing.window_length_s ({self.processing.window_length_s} s)."
            )

    @property
    def min_contiguous_s(self) -> float:
        """Minimum contiguous 3C segment length (s) required to form at least one window."""
        if self.input.min_contiguous_s is not None:
            return max(self.input.min_contiguous_s, self.processing.window_length_s)
        return self.processing.window_length_s

    @property
    def config_hash(self) -> str:
        """Deterministic 16-hex digest of scientific input & processing parameters."""
        payload = {
            "sampling_rate_hz": self.input.sampling_rate_hz,
            "response_state": self.input.response_state,
            "valid_passband_hz": self.input.valid_passband_hz,
            "component_sets": self.input.component_sets,
            "gap_guard_s": self.input.gap_guard_s,
            "min_contiguous_s": self.min_contiguous_s,
            "method": self.processing.method,
            "horizontal_definition": self.processing.horizontal_definition.value,
            "window_length_s": self.processing.window_length_s,
            "detrend": self.processing.detrend,
            "filter_corner_hz": self.processing.filter_corner_hz,
            "taper_type": self.processing.taper_type,
            "taper_width": self.processing.taper_width,
            "smoothing_operator": self.processing.smoothing_operator,
            "smoothing_bandwidth": self.processing.smoothing_bandwidth,
            "freq_min_hz": self.processing.freq_min_hz,
            "freq_max_hz": self.processing.freq_max_hz,
            "n_frequencies": self.processing.n_frequencies,
            "sta_lta_enabled": self.processing.sta_lta_enabled,
            "sta_s": self.processing.sta_s,
            "lta_s": self.processing.lta_s,
            "min_sta_lta_ratio": self.processing.min_sta_lta_ratio,
            "max_sta_lta_ratio": self.processing.max_sta_lta_ratio,
            "fdwra_enabled": self.processing.fdwra_enabled,
            "fdwra_n": self.processing.fdwra_n,
            "fdwra_max_iterations": self.processing.fdwra_max_iterations,
            "fdwra_search_range_hz": self.processing.fdwra_search_range_hz,
            "aggregation": self.processing.aggregation,
            "min_windows_per_day": self.processing.min_windows_per_day,
            "sigma_floor": self.processing.sigma_floor,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _require_mapping(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    section = data.get(key)
    if not isinstance(section, Mapping):
        raise ValueError(f"HVSR measure config requires a '{key}' mapping.")
    return section


def load_hvsr_measure_config(path: str | Path) -> HVSRMeasureConfig:
    """Load and validate an HVSR measurement YAML configuration file."""
    cfg_path = Path(path).expanduser().resolve()
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Config file must contain a YAML mapping: {cfg_path}")

    base_dir = cfg_path.parent
    in_raw = dict(_require_mapping(raw, "input"))
    proc_raw = dict(raw.get("processing") or {})
    out_raw = dict(_require_mapping(raw, "output"))
    run_raw = dict(_require_mapping(raw, "run"))

    if "sds_root" not in in_raw or "station_table" not in in_raw or "sampling_rate_hz" not in in_raw:
        raise ValueError(
            "input section requires 'sds_root', 'station_table', and 'sampling_rate_hz'."
        )
    in_raw["sds_root"] = _resolve_path(in_raw["sds_root"], base_dir)
    in_raw["station_table"] = _resolve_path(in_raw["station_table"], base_dir)
    if in_raw.get("valid_passband_hz") is not None:
        in_raw["valid_passband_hz"] = tuple(in_raw["valid_passband_hz"])

    if "dir" not in out_raw:
        raise ValueError("output section requires 'dir'.")
    out_raw["dir"] = _resolve_path(out_raw["dir"], base_dir)

    if "start_date" not in run_raw or "end_date" not in run_raw:
        raise ValueError("run section requires 'start_date' and 'end_date'.")
    if run_raw.get("stations") is not None:
        run_raw["stations"] = tuple(run_raw["stations"])

    return HVSRMeasureConfig(
        input=HVSRInputConfig(**in_raw),
        processing=HVSRProcessingConfig(**proc_raw),
        output=HVSROutputConfig(**out_raw),
        run=HVSRRunConfig(**run_raw),
        source_path=cfg_path,
    )
