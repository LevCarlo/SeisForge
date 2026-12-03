"""Orchestration driver for multi-station, multi-day SDS-to-``hvsrpy`` HVSR measurement."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import warnings

from joblib import Parallel, delayed

from seisforge.ant.ccf.config import StationRecord

from .adapter import hvsrpy_available, HvsrpyUnavailableError, measure_segments_with_hvsrpy
from .config import HVSRMeasureConfig
from .core import aggregate_daily_hvsr
from .io import (
    load_station_table,
    read_sds_station_day_3c,
    write_hvsr_inv_dat,
    write_hvsr_summary_csv,
    write_station_hvsr_netcdf,
)
from .models import DailyHVSRResult, StationHVSRResult

__all__ = [
    "HVSRMeasureRunSummary",
    "measure_station_hvsr",
    "run_hvsr_measure",
]


@dataclass(frozen=True)
class HVSRMeasureRunSummary:
    """Summary returned by :func:`run_hvsr_measure`."""

    results: tuple[StationHVSRResult, ...]
    netcdf_paths: tuple[Path, ...]
    dat_paths: tuple[Path, ...]
    summary_csv_path: Path | None
    failed_stations: tuple[tuple[str, str], ...]


def _station_matches_filter(station: StationRecord, filters: Sequence[str]) -> bool:
    net_sta = f"{station.network}.{station.station}"
    return (
        station.station in filters
        or net_sta in filters
        or station.seed_id in filters
    )


def measure_station_hvsr(
    station: StationRecord,
    config: HVSRMeasureConfig,
    *,
    dates: Sequence[str] | None = None,
) -> StationHVSRResult:
    """Measure and aggregate multi-day HVSR for one station from an SDS archive."""
    if not hvsrpy_available():
        raise HvsrpyUnavailableError(
            "The optional dependency 'hvsrpy' is required for HVSR measurement. "
            "Install it with `pip install \"seisforge[hvsr]\"` or `pip install hvsrpy`."
        )

    date_seq = tuple(dates) if dates is not None else config.run.date_list()
    keep_windows = config.processing.aggregation == "window"

    daily_results: list[DailyHVSRResult] = []
    for utc_date in date_seq:
        day_data = read_sds_station_day_3c(
            config.input.sds_root,
            station,
            utc_date,
            sampling_rate_hz=config.input.sampling_rate_hz,
            min_contiguous_s=config.min_contiguous_s,
            component_sets=config.input.component_sets,
            grid_tolerance_samples=config.input.grid_tolerance_samples,
            gap_guard_s=config.input.gap_guard_s,
        )
        day_res = measure_segments_with_hvsrpy(
            day_data.segments,
            config.processing,
            utc_date=utc_date,
            channels=day_data.channels,
            input_fingerprint=day_data.input_fingerprint,
            keep_window_amplitudes=keep_windows,
        )
        if day_data.missing_reason and day_res.skipped_reason == "no_contiguous_segments":
            day_res = DailyHVSRResult(
                utc_date=day_res.utc_date,
                frequency_hz=day_res.frequency_hz,
                hv_median=day_res.hv_median,
                hv_log_std=day_res.hv_log_std,
                n_windows_total=day_res.n_windows_total,
                n_windows_valid=day_res.n_windows_valid,
                peak_frequency_hz=day_res.peak_frequency_hz,
                peak_amplitude=day_res.peak_amplitude,
                window_amplitudes=day_res.window_amplitudes,
                channels=day_res.channels,
                input_fingerprint=day_res.input_fingerprint,
                skipped_reason=day_data.missing_reason,
            )
        daily_results.append(day_res)

    return aggregate_daily_hvsr(
        station,
        daily_results,
        horizontal_definition=config.processing.horizontal_definition,
        method=config.processing.method,
        aggregation=config.processing.aggregation,
        sigma_floor=config.processing.sigma_floor,
        peak_search_range_hz=config.processing.fdwra_search_range_hz,
    )


def _process_one_station(
    station: StationRecord,
    config: HVSRMeasureConfig,
    dates: tuple[str, ...],
) -> tuple[str, StationHVSRResult | None, str | None]:
    label = f"{station.network}.{station.station}"
    try:
        res = measure_station_hvsr(station, config, dates=dates)
        return label, res, None
    except Exception as exc:
        return label, None, str(exc)


def run_hvsr_measure(
    config: HVSRMeasureConfig,
    *,
    dates: Sequence[str] | None = None,
    stations: Sequence[str] | None = None,
    max_workers: int | None = None,
    overwrite: bool | None = None,
) -> HVSRMeasureRunSummary:
    """Run HVSR measurement across all selected stations and write self-describing outputs."""
    if not hvsrpy_available():
        raise HvsrpyUnavailableError(
            "The optional dependency 'hvsrpy' is required for HVSR measurement. "
            "Install it with `pip install \"seisforge[hvsr]\"` or `pip install hvsrpy`."
        )

    all_stations = load_station_table(
        config.input.station_table,
        expected_response_state=config.input.response_state,
    )
    station_filter = tuple(stations) if stations is not None else config.run.stations
    if station_filter is not None:
        selected = tuple(s for s in all_stations if _station_matches_filter(s, station_filter))
        if not selected:
            raise ValueError(
                f"No stations matched filter {station_filter!r} in {config.input.station_table}."
            )
    else:
        selected = all_stations

    date_seq = tuple(dates) if dates is not None else config.run.date_list()
    workers = int(max_workers) if max_workers is not None else config.run.max_workers
    do_overwrite = config.output.overwrite if overwrite is None else bool(overwrite)

    out_dir = config.output.dir
    dat_dir = out_dir / "inv_dat"
    summary_path = out_dir / "hvsr_summary.csv"

    # Fail fast before expensive processing if overwrite=False and outputs already exist.
    if not do_overwrite:
        for st in selected:
            nc_path = out_dir / f"{st.network}.{st.station}.hvsr.nc"
            if nc_path.exists():
                raise FileExistsError(
                    f"Output already exists: {nc_path}. Pass --overwrite or set output.overwrite: true."
                )
            if config.output.export_inv_dat:
                dat_path = dat_dir / f"{st.network}.{st.station}.hv.dat"
                if dat_path.exists():
                    raise FileExistsError(
                        f"Output already exists: {dat_path}. Pass --overwrite or set output.overwrite: true."
                    )

    if workers == 1 or len(selected) == 1:
        outcomes = [_process_one_station(st, config, date_seq) for st in selected]
    else:
        outcomes = Parallel(n_jobs=min(workers, len(selected)))(
            delayed(_process_one_station)(st, config, date_seq) for st in selected
        )

    results: list[StationHVSRResult] = []
    nc_paths: list[Path] = []
    dat_paths: list[Path] = []
    failed: list[tuple[str, str]] = []

    extra_attrs = {
        "config_hash": config.config_hash,
        "sampling_rate_hz": float(config.input.sampling_rate_hz),
        "window_length_s": float(config.processing.window_length_s),
        "detrend": config.processing.detrend,
        "smoothing_operator": config.processing.smoothing_operator,
        "smoothing_bandwidth": float(config.processing.smoothing_bandwidth),
        "sta_lta_enabled": str(config.processing.sta_lta_enabled).lower(),
        "fdwra_enabled": str(config.processing.fdwra_enabled).lower(),
        "date_start": date_seq[0],
        "date_end": date_seq[-1],
    }

    for label, res, err in outcomes:
        if err is not None or res is None:
            failed.append((label, err or "unknown error"))
            warnings.warn(f"HVSR measurement failed for {label}: {err}", UserWarning, stacklevel=2)
            continue

        results.append(res)
        nc_path = out_dir / f"{res.station.network}.{res.station.station}.hvsr.nc"
        nc_paths.append(
            write_station_hvsr_netcdf(
                res,
                nc_path,
                overwrite=do_overwrite,
                compression_level=config.output.compression_level,
                extra_attrs=extra_attrs,
            )
        )
        if config.output.export_inv_dat:
            dat_path = dat_dir / f"{res.station.network}.{res.station.station}.hv.dat"
            dat_paths.append(
                write_hvsr_inv_dat(
                    res,
                    dat_path,
                    overwrite=do_overwrite,
                    freq_min_hz=config.output.dat_freq_min_hz,
                    freq_max_hz=config.output.dat_freq_max_hz,
                    sigma_floor=config.processing.sigma_floor,
                )
            )

    written_summary: Path | None = None
    if results:
        written_summary = write_hvsr_summary_csv(
            results,
            summary_path,
            overwrite=do_overwrite or summary_path.exists(),
        )

    return HVSRMeasureRunSummary(
        results=tuple(results),
        netcdf_paths=tuple(nc_paths),
        dat_paths=tuple(dat_paths),
        summary_csv_path=written_summary,
        failed_stations=tuple(failed),
    )
