"""3-component SDS waveform reader and self-describing HVSR product I/O."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import replace
from datetime import date, datetime, timezone
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import xarray as xr

from seisforge.ant.ccf.config import StationRecord
from seisforge.ant.ccf.io import (
    _fingerprint_files,
    _map_stream_onto_grid,
    load_station_table,
    sds_file_path,
    write_netcdf,
)
from seisforge.provenance import software_provenance

from .adapter import hvsrpy_version
from .core import extract_contiguous_3c_segments, hvsr_to_period_table
from .models import Day3CData, Station3CChannels, StationHVSRResult

__all__ = [
    "load_station_table",
    "read_sds_station_day_3c",
    "resolve_station_3c_channels",
    "station_hvsr_to_xarray",
    "write_hvsr_inv_dat",
    "write_hvsr_summary_csv",
    "write_station_hvsr_netcdf",
]

_SECONDS_PER_DAY = 86400.0


def _channel_prefix(channel: str) -> str:
    ch = str(channel).strip()
    if len(ch) < 2:
        raise ValueError(f"Expected a 2- or 3-character SEED channel code, got {channel!r}.")
    return ch[:-1] if len(ch) >= 3 else ch


def resolve_station_3c_channels(
    sds_root: str | Path,
    station: StationRecord,
    utc_date: str | date,
    component_sets: Sequence[tuple[str, str, str]] = (("N", "E", "Z"), ("1", "2", "Z")),
) -> tuple[Station3CChannels, tuple[Path, Path, Path]] | None:
    """Resolve existing (NS, EW, VT) SDS files for one station on ``utc_date``.

    The 2-character band/instrument prefix is taken from ``station.channel``
    (e.g. ``"BHZ"`` -> ``"BH"``), and each tuple in ``component_sets`` is tried
    in order until all three daily SDS files exist.
    """
    prefix = _channel_prefix(station.channel)
    for ns_code, ew_code, vt_code in component_sets:
        ch_ns = f"{prefix}{ns_code}"
        ch_ew = f"{prefix}{ew_code}"
        ch_vt = f"{prefix}{vt_code}"
        p_ns = sds_file_path(sds_root, replace(station, channel=ch_ns), utc_date)
        p_ew = sds_file_path(sds_root, replace(station, channel=ch_ew), utc_date)
        p_vt = sds_file_path(sds_root, replace(station, channel=ch_vt), utc_date)
        if p_ns.exists() and p_ew.exists() and p_vt.exists():
            return Station3CChannels(ns=ch_ns, ew=ch_ew, vt=ch_vt), (p_ns, p_ew, p_vt)
    return None


def read_sds_station_day_3c(
    sds_root: str | Path,
    station: StationRecord,
    utc_date: str | date,
    *,
    sampling_rate_hz: float,
    min_contiguous_s: float,
    component_sets: Sequence[tuple[str, str, str]] = (("N", "E", "Z"), ("1", "2", "Z")),
    grid_tolerance_samples: float = 1e-3,
    gap_guard_s: float = 2.0,
) -> Day3CData:
    """Read one UTC day of 3C SDS MiniSEED data and return gap-free segments."""
    from obspy import read as obspy_read

    d = date.fromisoformat(utc_date) if isinstance(utc_date, str) else utc_date
    date_str = d.isoformat()
    resolved = resolve_station_3c_channels(sds_root, station, d, component_sets=component_sets)
    if resolved is None:
        return Day3CData(
            utc_date=date_str,
            station=station,
            channels=None,
            segments=(),
            sampling_rate_hz=float(sampling_rate_hz),
            input_fingerprint="",
            missing_reason="missing_3c_sds_files",
        )

    channels, (p_ns, p_ew, p_vt) = resolved
    day_start_epoch_s = datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()
    n_samples_day = int(round(_SECONDS_PER_DAY * float(sampling_rate_hz)))

    st_ns = obspy_read(str(p_ns))
    st_ew = obspy_read(str(p_ew))
    st_vt = obspy_read(str(p_vt))

    ns, valid_ns = _map_stream_onto_grid(
        st_ns,
        grid_start_epoch_s=day_start_epoch_s,
        n_samples=n_samples_day,
        sampling_rate_hz=sampling_rate_hz,
        grid_tolerance_samples=grid_tolerance_samples,
        file_label=str(p_ns),
    )
    ew, valid_ew = _map_stream_onto_grid(
        st_ew,
        grid_start_epoch_s=day_start_epoch_s,
        n_samples=n_samples_day,
        sampling_rate_hz=sampling_rate_hz,
        grid_tolerance_samples=grid_tolerance_samples,
        file_label=str(p_ew),
    )
    vt, valid_vt = _map_stream_onto_grid(
        st_vt,
        grid_start_epoch_s=day_start_epoch_s,
        n_samples=n_samples_day,
        sampling_rate_hz=sampling_rate_hz,
        grid_tolerance_samples=grid_tolerance_samples,
        file_label=str(p_vt),
    )

    joint_valid = valid_ns & valid_ew & valid_vt
    min_samples = int(round(float(min_contiguous_s) * float(sampling_rate_hz)))
    gap_guard_samples = int(round(float(gap_guard_s) * float(sampling_rate_hz)))
    segments = extract_contiguous_3c_segments(
        ns,
        ew,
        vt,
        joint_valid,
        sampling_rate_hz=sampling_rate_hz,
        day_start_epoch_s=day_start_epoch_s,
        min_samples=max(1, min_samples),
        gap_guard_samples=max(0, gap_guard_samples),
    )
    fp = _fingerprint_files((p_ns, p_ew, p_vt), Path(sds_root))
    return Day3CData(
        utc_date=date_str,
        station=station,
        channels=channels,
        segments=segments,
        sampling_rate_hz=float(sampling_rate_hz),
        input_fingerprint=fp,
        missing_reason=None if segments else "no_contiguous_segments",
    )


def station_hvsr_to_xarray(
    result: StationHVSRResult,
    *,
    extra_attrs: dict[str, Any] | None = None,
) -> xr.Dataset:
    """Convert a :class:`StationHVSRResult` into a self-describing xarray Dataset."""
    attrs: dict[str, Any] = {
        **software_provenance(),
        "hvsrpy_version": hvsrpy_version(),
        "network": result.station.network,
        "station": result.station.station,
        "location": result.station.location,
        "seed_id": result.station.seed_id,
        "channels_3c": result.channels.label if result.channels is not None else "unknown",
        "latitude_deg": float(result.station.latitude_deg),
        "longitude_deg": float(result.station.longitude_deg),
        "elevation_m": float(result.station.elevation_m),
        "response_state": result.station.response_state,
        "instrument_model": result.station.instrument_model,
        "method": result.method,
        "horizontal_definition": result.horizontal_definition.value,
        "aggregation": result.aggregation,
        "sigma_source": result.sigma_source,
        "n_days_attempted": int(result.n_days_attempted),
        "n_days_valid": int(result.n_days_valid),
        "n_windows_total": int(result.n_windows_total),
        "n_windows_valid": int(result.n_windows_valid),
        "peak_frequency_hz": float(result.peak_frequency_hz),
        "peak_amplitude": float(result.peak_amplitude),
        "input_fingerprint": result.input_fingerprint,
    }
    if extra_attrs:
        for key, value in extra_attrs.items():
            attrs[key] = "" if value is None else value

    return xr.Dataset(
        data_vars={
            "period_s": (("frequency_hz",), result.period_s, {"units": "s"}),
            "hv_median": (
                ("frequency_hz",),
                result.hv_median,
                {"description": "Lognormal geometric mean (median) H/V ratio"},
            ),
            "hv_log_std": (
                ("frequency_hz",),
                result.hv_log_std,
                {"description": "Sample standard deviation of ln(H/V)"},
            ),
            "hv_linear_std": (
                ("frequency_hz",),
                result.hv_linear_std,
                {"description": "Symmetric linear 1-sigma half-width 0.5*(upper - lower)"},
            ),
            "hv_lower_1sigma": (
                ("frequency_hz",),
                result.hv_lower_1sigma,
                {"description": "Lognormal -1 sigma envelope exp(mu - sigma_ln)"},
            ),
            "hv_upper_1sigma": (
                ("frequency_hz",),
                result.hv_upper_1sigma,
                {"description": "Lognormal +1 sigma envelope exp(mu + sigma_ln)"},
            ),
            "daily_hv_median": (
                ("date", "frequency_hz"),
                result.daily_hv_median,
                {"description": "Per-day median H/V curve (NaN for skipped days)"},
            ),
            "daily_hv_log_std": (
                ("date", "frequency_hz"),
                result.daily_hv_log_std,
                {"description": "Per-day intra-day std of ln(H/V) (NaN for skipped days)"},
            ),
            "daily_n_windows_total": (("date",), result.daily_n_windows_total),
            "daily_n_windows_valid": (("date",), result.daily_n_windows_valid),
        },
        coords={
            "frequency_hz": ("frequency_hz", result.frequency_hz, {"units": "Hz"}),
            "date": ("date", np.asarray(result.daily_dates, dtype=str)),
        },
        attrs=attrs,
    )


def write_station_hvsr_netcdf(
    result: StationHVSRResult,
    path: str | Path,
    *,
    overwrite: bool = False,
    compression_level: int = 4,
    extra_attrs: dict[str, Any] | None = None,
) -> Path:
    """Atomically write a station HVSR result to NetCDF4/HDF5."""
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing HVSR output: {out_path} (pass overwrite=True)."
        )
    ds = station_hvsr_to_xarray(result, extra_attrs=extra_attrs)
    write_netcdf(ds, out_path, overwrite=overwrite, compression_level=compression_level)
    return out_path


def write_hvsr_inv_dat(
    result: StationHVSRResult,
    path: str | Path,
    *,
    overwrite: bool = False,
    freq_min_hz: float | None = None,
    freq_max_hz: float | None = None,
    sigma_floor: float = 0.0,
) -> Path:
    """Write a 3-column ``(period_s, hv, sigma)`` file readable by ``seisforge.inv.io.read_hv_dat``."""
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing HVSR .dat output: {out_path} (pass overwrite=True)."
        )
    periods_s, hv, sigma = hvsr_to_period_table(
        result.frequency_hz,
        result.hv_median,
        result.hv_linear_std,
        freq_min_hz=freq_min_hz,
        freq_max_hz=freq_max_hz,
        sigma_floor=sigma_floor,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prov = software_provenance()
    lines = [
        f"# station: {result.station.network}.{result.station.station}",
        f"# channels_3c: {result.channels.label if result.channels is not None else 'unknown'}",
        f"# method: {result.method}",
        f"# horizontal_definition: {result.horizontal_definition.value}",
        f"# aggregation: {result.aggregation} (sigma_source={result.sigma_source})",
        f"# dates: {result.daily_dates[0]} .. {result.daily_dates[-1]} "
        f"(valid_days={result.n_days_valid}/{result.n_days_attempted}, "
        f"valid_windows={result.n_windows_valid}/{result.n_windows_total})",
        f"# peak_frequency_hz: {result.peak_frequency_hz:.6g}",
        f"# peak_amplitude: {result.peak_amplitude:.6g}",
        f"# seisforge_version: {prov['seisforge_version']}  hvsrpy_version: {hvsrpy_version()}",
        "# columns: period_s  hv_median  sigma_linear",
    ]
    for p, v, s in zip(periods_s, hv, sigma):
        lines.append(f"{p:.8g} {v:.8g} {s:.8g}")
    content = "\n".join(lines) + "\n"

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path


def write_hvsr_summary_csv(
    results: Sequence[StationHVSRResult],
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a per-station HVSR summary table (coordinates, peaks, QC counts)."""
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing HVSR summary: {out_path} (pass overwrite=True)."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "network",
        "station",
        "location",
        "channels_3c",
        "latitude_deg",
        "longitude_deg",
        "elevation_m",
        "horizontal_definition",
        "method",
        "aggregation",
        "sigma_source",
        "n_days_attempted",
        "n_days_valid",
        "n_windows_total",
        "n_windows_valid",
        "peak_frequency_hz",
        "peak_amplitude",
    ]
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for res in results:
                writer.writerow(
                    {
                        "network": res.station.network,
                        "station": res.station.station,
                        "location": res.station.location,
                        "channels_3c": res.channels.label if res.channels is not None else "",
                        "latitude_deg": res.station.latitude_deg,
                        "longitude_deg": res.station.longitude_deg,
                        "elevation_m": res.station.elevation_m,
                        "horizontal_definition": res.horizontal_definition.value,
                        "method": res.method,
                        "aggregation": res.aggregation,
                        "sigma_source": res.sigma_source,
                        "n_days_attempted": res.n_days_attempted,
                        "n_days_valid": res.n_days_valid,
                        "n_windows_total": res.n_windows_total,
                        "n_windows_valid": res.n_windows_valid,
                        "peak_frequency_hz": f"{res.peak_frequency_hz:.6g}",
                        "peak_amplitude": f"{res.peak_amplitude:.6g}",
                    }
                )
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path
