"""Orchestration driver for multi-day 3-component SDS ambient-noise autocorrelation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
from scipy import signal
import xarray as xr

from seisforge.ant.ccf.config import StationRecord, parse_date_list
from seisforge.ant.ccf.io import read_sds_day_zz, sds_file_path, write_netcdf
from seisforge.provenance import software_provenance

from .core import combine_horizontal_acf, correlate_autocorr_day
from .models import ACFProcessingConfig, ACFStabilityReport
from .qc import evaluate_acf_stability

__all__ = [
    "ACFArrayResult",
    "acf_result_to_xarray",
    "resolve_component_stations",
    "run_sds_acf",
    "stack_daily_acfs",
]

_COMPONENT_SUFFIX_CANDIDATES: dict[str, tuple[str, ...]] = {
    "ZZ": ("Z",),
    "EE": ("E", "2"),
    "NN": ("N", "1"),
}


@dataclass(frozen=True)
class ACFArrayResult:
    """Multi-day, multi-component single-station ACF collection for an array."""

    station_ids: tuple[str, ...]
    dates: tuple[str, ...]
    lag_s: np.ndarray
    sampling_rate_hz: float
    cc_type: str
    stack_method: str
    daily_acfs: dict[str, np.ndarray]
    stacked_acfs: dict[str, np.ndarray]
    n_windows: dict[str, np.ndarray]
    stability: dict[str, tuple[ACFStabilityReport, ...]]


def _channel_prefix(channel: str) -> str:
    ch = str(channel).strip()
    if len(ch) < 2:
        raise ValueError(f"Expected a 2- or 3-character SEED channel code, got {channel!r}.")
    return ch[:-1] if len(ch) >= 3 else ch


def resolve_component_stations(
    sds_root: str | Path,
    stations: Sequence[StationRecord],
    component: str,
    dates: Sequence[str],
) -> tuple[StationRecord, ...]:
    """Map station records to the channel code for ``component`` (``ZZ``, ``EE``, or ``NN``).

    For ``EE`` / ``NN``, checks the first date with an existing file to pick
    between ``E/N`` and ``2/1`` component naming; falls back to the primary
    suffix (``Z``, ``E``, ``N``) if no file exists on any date.
    """
    comp = str(component).upper()
    if comp not in _COMPONENT_SUFFIX_CANDIDATES:
        raise ValueError(
            f"component must be one of {tuple(_COMPONENT_SUFFIX_CANDIDATES)}, got {component!r}."
        )
    suffixes = _COMPONENT_SUFFIX_CANDIDATES[comp]
    resolved: list[StationRecord] = []
    for sta in stations:
        prefix = _channel_prefix(sta.channel)
        chosen = f"{prefix}{suffixes[0]}"
        if len(suffixes) > 1:
            found = False
            for d in dates:
                for suf in suffixes:
                    cand_ch = f"{prefix}{suf}"
                    if sds_file_path(sds_root, replace(sta, channel=cand_ch), d).exists():
                        chosen = cand_ch
                        found = True
                        break
                if found:
                    break
        resolved.append(replace(sta, channel=chosen))
    return tuple(resolved)


def stack_daily_acfs(
    daily_acfs: np.ndarray,
    n_windows: np.ndarray,
    *,
    method: str = "linear",
    pws_nu: float = 2.0,
) -> np.ndarray:
    """Stack daily non-negative-lag ACFs across days (``linear`` or ``pws``).

    Parameters
    ----------
    daily_acfs : ndarray, shape (n_days, n_stations, n_lags)
        Daily window-averaged autocorrelations (lags ``[0, ..., max_lag_s]``).
    n_windows : ndarray of int, shape (n_days, n_stations)
        Valid window counts per day and station.
    method : {"linear", "pws"}, optional
        Window-weighted linear stack (default) or Phase-Weighted Stack
        (Schimmel & Paulssen 1997) evaluated on the even-mirrored two-sided
        trace to avoid Hilbert edge artefacts at ``t = 0``.
    pws_nu : float, optional
        Phase-coherence exponent for ``pws`` (assumed default: 2.0).

    Returns
    -------
    stacked : ndarray, shape (n_stations, n_lags)
        Stacked autocorrelation per station (NaN where total windows == 0).
    """
    daily = np.asarray(daily_acfs, dtype=np.float64)
    nwin = np.asarray(n_windows, dtype=np.float64)
    if daily.ndim != 3 or nwin.shape != daily.shape[:2]:
        raise ValueError("daily_acfs must have shape (n_days, n_stations, n_lags) matching n_windows.")
    if method not in {"linear", "pws"}:
        raise ValueError(f"method must be 'linear' or 'pws', got {method!r}.")

    _, n_stations, n_lags = daily.shape
    total_win = np.sum(nwin, axis=0)
    weighted_sum = np.sum(daily * nwin[:, :, None], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        linear = np.where(total_win[:, None] > 0.0, weighted_sum / total_win[:, None], np.nan)

    if method == "linear":
        return linear

    stacked = np.full((n_stations, n_lags), np.nan, dtype=np.float64)
    for s_idx in range(n_stations):
        valid_days = np.flatnonzero(nwin[:, s_idx] > 0)
        if len(valid_days) == 0:
            continue
        # Mirror even ACF around t = 0: [-max_lag, ..., 0, ..., +max_lag]
        pos = daily[valid_days, s_idx, :]  # (n_valid, n_lags)
        two_sided = np.concatenate([pos[:, :0:-1], pos], axis=1)
        analytic = signal.hilbert(two_sided, axis=1)
        amp = np.abs(analytic)
        unit = np.where(amp > 0.0, analytic / np.where(amp > 0.0, amp, 1.0), 0.0)
        coherence = np.abs(np.mean(unit, axis=0)) ** float(pws_nu)
        coherence_pos = coherence[n_lags - 1 :]
        stacked[s_idx] = linear[s_idx] * coherence_pos
    return stacked


def acf_result_to_xarray(result: ACFArrayResult) -> xr.Dataset:
    """Convert :class:`ACFArrayResult` into a self-describing xarray Dataset."""
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for comp, stacked in result.stacked_acfs.items():
        data_vars[f"acf_stack_{comp}"] = (("station", "lag_s"), stacked)
    for comp, daily in result.daily_acfs.items():
        data_vars[f"acf_daily_{comp}"] = (("date", "station", "lag_s"), daily)
    for comp, nwin in result.n_windows.items():
        data_vars[f"n_windows_{comp}"] = (("date", "station"), nwin)

    attrs = {
        "sampling_rate_hz": float(result.sampling_rate_hz),
        "cc_type": str(result.cc_type),
        "stack_method": str(result.stack_method),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **software_provenance(),
    }
    return xr.Dataset(
        data_vars=data_vars,
        coords={
            "station": list(result.station_ids),
            "date": list(result.dates),
            "lag_s": result.lag_s,
        },
        attrs=attrs,
    )


def run_sds_acf(
    sds_root: str | Path,
    stations: Sequence[StationRecord],
    *,
    config: ACFProcessingConfig,
    dates: Sequence[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    components: Sequence[str] = ("ZZ", "EE", "NN"),
    stack_method: str = "linear",
    pws_nu: float = 2.0,
    compute_hh: bool = True,
    gap_guard_s: float = 0.0,
    grid_tolerance_samples: float = 1e-3,
    output_netcdf: str | Path | None = None,
    overwrite: bool = False,
) -> ACFArrayResult:
    """Compute multi-day single-station autocorrelations from an SDS archive.

    Parameters
    ----------
    sds_root : path-like
        Root directory of a standard SDS MiniSEED archive.
    stations : sequence of StationRecord
        Stations to process (typically loaded via ``load_station_table``).
    config : ACFProcessingConfig
        Validated autocorrelation processing parameters.
    dates, start_date, end_date :
        Explicit ISO dates or inclusive ``[start_date, end_date]`` range.
    components : sequence of {"ZZ", "EE", "NN"}, optional
        Components to compute (default: ``("ZZ", "EE", "NN")``).
    stack_method : {"linear", "pws"}, optional
        Multi-day stacking method (default: ``"linear"``).
    pws_nu : float, optional
        Exponent for ``stack_method="pws"`` (assumed default: 2.0).
    compute_hh : bool, optional
        If True and both ``"EE"`` and ``"NN"`` are present, also compute the
        isotropic horizontal stack ``HH = 0.5 * (EE + NN)``.
    output_netcdf : path-like, optional
        Optional path to save the resulting NetCDF4 dataset (refuses to
        overwrite unless ``overwrite=True``).
    """
    date_list = parse_date_list(dates=dates, start_date=start_date, end_date=end_date)
    if not stations:
        raise ValueError("stations must not be empty.")
    comps = tuple(str(c).upper() for c in components)
    for comp in comps:
        if comp not in _COMPONENT_SUFFIX_CANDIDATES:
            raise ValueError(
                f"component must be one of {tuple(_COMPONENT_SUFFIX_CANDIDATES)}, got {comp!r}."
            )
    if output_netcdf is not None and Path(output_netcdf).exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing ACF output {output_netcdf}; pass overwrite=True."
        )

    fs_hz = float(config.sampling_rate_hz)
    window_samples = int(round(config.window_length_s * fs_hz))
    step_samples = int(round(config.window_step_s * fs_hz))
    max_lag_samples = int(round(config.max_lag_s * fs_hz))
    lag_guard_samples = int(round(config.lag_guard_s * fs_hz))
    ram_half_samples = (
        None
        if config.ram_half_width_s is None
        else int(round(config.ram_half_width_s * fs_hz))
    )

    n_days = len(date_list)
    n_stations = len(stations)
    n_lags = max_lag_samples + 1
    lag_s = np.arange(n_lags, dtype=np.float64) / fs_hz
    station_ids = tuple(sta.station_id for sta in stations)

    daily_acfs: dict[str, np.ndarray] = {}
    stacked_acfs: dict[str, np.ndarray] = {}
    n_windows_map: dict[str, np.ndarray] = {}
    stability_map: dict[str, tuple[ACFStabilityReport, ...]] = {}

    for comp in comps:
        comp_stations = resolve_component_stations(sds_root, stations, comp, date_list)
        daily_arr = np.zeros((n_days, n_stations, n_lags), dtype=np.float64)
        nwin_arr = np.zeros((n_days, n_stations), dtype=np.int64)

        for d_idx, utc_date in enumerate(date_list):
            day_data = read_sds_day_zz(
                sds_root,
                comp_stations,
                date.fromisoformat(utc_date),
                sampling_rate_hz=fs_hz,
                extra_next_day_s=0.0,
                grid_tolerance_samples=grid_tolerance_samples,
                gap_guard_s=gap_guard_s,
                allow_missing_next_day=True,
            )
            _, acf_day, nwin_day = correlate_autocorr_day(
                day_data.waveforms,
                day_data.valid_mask,
                sampling_rate_hz=fs_hz,
                window_samples=window_samples,
                step_samples=step_samples,
                max_lag_samples=max_lag_samples,
                lag_guard_samples=lag_guard_samples,
                cc_type=config.cc_type,
                bandpass=config.bandpass,
                whiten=config.whiten,
                whiten_mode=config.whiten_mode,
                ram_half_width_samples=ram_half_samples,
                taper_fraction=config.taper_fraction,
                target_twtt_max_s=config.target_twtt_max_s,
                min_whiten_bandwidth_factor=config.min_whiten_bandwidth_factor,
            )
            daily_arr[d_idx] = acf_day
            nwin_arr[d_idx] = nwin_day

        daily_acfs[comp] = daily_arr
        n_windows_map[comp] = nwin_arr
        stacked_acfs[comp] = stack_daily_acfs(
            daily_arr,
            nwin_arr,
            method=stack_method,
            pws_nu=pws_nu,
        )
        stability_map[comp] = tuple(
            evaluate_acf_stability(daily_arr[:, s_idx, :]) for s_idx in range(n_stations)
        )

    if compute_hh and "EE" in daily_acfs and "NN" in daily_acfs:
        daily_hh = combine_horizontal_acf(daily_acfs["EE"], daily_acfs["NN"])
        nwin_hh = np.minimum(n_windows_map["EE"], n_windows_map["NN"])
        daily_acfs["HH"] = daily_hh
        n_windows_map["HH"] = nwin_hh
        stacked_acfs["HH"] = stack_daily_acfs(
            daily_hh,
            nwin_hh,
            method=stack_method,
            pws_nu=pws_nu,
        )
        stability_map["HH"] = tuple(
            evaluate_acf_stability(daily_hh[:, s_idx, :]) for s_idx in range(n_stations)
        )

    result = ACFArrayResult(
        station_ids=station_ids,
        dates=date_list,
        lag_s=lag_s,
        sampling_rate_hz=fs_hz,
        cc_type=config.cc_type,
        stack_method=stack_method,
        daily_acfs=daily_acfs,
        stacked_acfs=stacked_acfs,
        n_windows=n_windows_map,
        stability=stability_map,
    )

    if output_netcdf is not None:
        ds = acf_result_to_xarray(result)
        write_netcdf(ds, output_netcdf, overwrite=overwrite)

    return result
