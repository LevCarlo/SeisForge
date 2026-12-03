"""Pure array utilities for 3C segment extraction, lognormal aggregation, and export tables.

All functions in this module operate exclusively on NumPy arrays and immutable
models with no file I/O and no ``hvsrpy`` dependency.

Conventions
-----------
- Multi-window and multi-day HVSR statistics follow a lognormal model
  (Cox et al., 2020): the central curve is the geometric mean
  ``exp(mean(ln(HV)))``, and ``hv_log_std`` is the sample standard deviation
  of ``ln(HV)`` (``ddof=1`` when ``n >= 2``, ``0.0`` when ``n == 1``).
- Linear 1-sigma uncertainty for Gaussian-likelihood inversion consumers
  (e.g. ``seisforge.inv.io.read_hv_dat``) is computed as the symmetric
  half-width of the lognormal 1-sigma envelope:
  ``0.5 * (exp(mu + s) - exp(mu - s)) = hv_median * sinh(hv_log_std)``,
  which reduces to ``hv_median * hv_log_std`` for small ``hv_log_std``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from seisforge.ant.ccf.config import StationRecord
from seisforge.hvsr.models import HorizontalDefinition

from .models import Contiguous3CSegment, DailyHVSRResult, Station3CChannels, StationHVSRResult

__all__ = [
    "aggregate_daily_hvsr",
    "extract_contiguous_3c_segments",
    "find_primary_peak",
    "hvsr_to_period_table",
    "lognormal_curve_stats",
]

FloatArray = NDArray[np.float64]


def _dilate_invalid_mask(valid_mask: NDArray[np.bool_], guard_samples: int) -> NDArray[np.bool_]:
    """Shrink ``valid_mask`` by ``guard_samples`` around every invalid sample."""
    mask = np.asarray(valid_mask, dtype=bool).copy()
    if guard_samples <= 0 or mask.size == 0 or np.all(mask):
        return mask
    invalid = ~mask
    if np.all(invalid):
        return np.zeros_like(mask)
    kernel_size = 2 * int(guard_samples) + 1
    dilated = (
        np.convolve(
            invalid.astype(np.int32),
            np.ones(kernel_size, dtype=np.int32),
            mode="same",
        )
        > 0
    )
    return ~dilated


def extract_contiguous_3c_segments(
    ns: NDArray[np.floating],
    ew: NDArray[np.floating],
    vt: NDArray[np.floating],
    valid_mask: NDArray[np.bool_],
    *,
    sampling_rate_hz: float,
    day_start_epoch_s: float,
    min_samples: int,
    gap_guard_samples: int = 0,
) -> tuple[Contiguous3CSegment, ...]:
    """Slice 3-component arrays into gap-free contiguous segments without zero-padding.

    Parameters
    ----------
    ns, ew, vt : 1D arrays of equal length
        Orthogonal horizontal (N/1, E/2) and vertical (Z) waveforms mapped onto
        the same uniform time grid.
    valid_mask : 1D bool array
        Joint validity mask (True where all three components have finite data).
    sampling_rate_hz : float
        Sampling rate in Hz.
    day_start_epoch_s : float
        UTC epoch timestamp (s) of sample index 0.
    min_samples : int
        Minimum segment length in samples; shorter segments are discarded.
    gap_guard_samples : int
        Number of valid samples to trim on both sides of any gap.
    """
    ns_arr = np.asarray(ns, dtype=np.float64)
    ew_arr = np.asarray(ew, dtype=np.float64)
    vt_arr = np.asarray(vt, dtype=np.float64)
    if not (ns_arr.ndim == ew_arr.ndim == vt_arr.ndim == 1):
        raise ValueError("ns, ew, and vt must be 1D arrays.")
    if not (ns_arr.size == ew_arr.size == vt_arr.size):
        raise ValueError("ns, ew, and vt must have identical lengths.")
    if sampling_rate_hz <= 0.0:
        raise ValueError(f"sampling_rate_hz must be > 0, got {sampling_rate_hz}.")
    if min_samples < 1:
        raise ValueError(f"min_samples must be >= 1, got {min_samples}.")

    joint_valid = (
        np.asarray(valid_mask, dtype=bool)
        & np.isfinite(ns_arr)
        & np.isfinite(ew_arr)
        & np.isfinite(vt_arr)
    )
    safe_valid = _dilate_invalid_mask(joint_valid, int(gap_guard_samples))
    if not np.any(safe_valid):
        return ()

    padded = np.concatenate(([False], safe_valid, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    dt_s = 1.0 / float(sampling_rate_hz)
    segments: list[Contiguous3CSegment] = []
    for start, end in zip(starts, ends):
        if int(end - start) < int(min_samples):
            continue
        seg_ns = np.array(ns_arr[start:end], dtype=np.float64, copy=True)
        seg_ew = np.array(ew_arr[start:end], dtype=np.float64, copy=True)
        seg_vt = np.array(vt_arr[start:end], dtype=np.float64, copy=True)
        seg_ns.setflags(write=False)
        seg_ew.setflags(write=False)
        seg_vt.setflags(write=False)
        segments.append(
            Contiguous3CSegment(
                ns=seg_ns,
                ew=seg_ew,
                vt=seg_vt,
                dt_s=dt_s,
                start_epoch_s=float(day_start_epoch_s) + float(start) * dt_s,
            )
        )
    return tuple(segments)


def lognormal_curve_stats(
    curves: NDArray[np.floating],
    *,
    sigma_floor: float = 0.0,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Compute lognormal central curve and uncertainty envelopes across axis 0.

    Parameters
    ----------
    curves : 2D array of shape ``(n_samples, n_frequencies)``
        Strictly positive H/V curves.
    sigma_floor : float
        Lower bound applied to the returned linear 1-sigma uncertainty.

    Returns
    -------
    hv_median, hv_log_std, hv_lower_1sigma, hv_upper_1sigma, hv_linear_std
    """
    arr = np.asarray(curves, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"curves must be a non-empty 2D array, got shape {arr.shape}.")
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("curves must contain strictly positive finite H/V values.")

    log_vals = np.log(arr)
    mean_log = np.mean(log_vals, axis=0)
    if arr.shape[0] >= 2:
        std_log = np.std(log_vals, axis=0, ddof=1)
    else:
        std_log = np.zeros_like(mean_log)

    hv_median = np.exp(mean_log)
    hv_lower = np.exp(mean_log - std_log)
    hv_upper = np.exp(mean_log + std_log)
    hv_linear_std = 0.5 * (hv_upper - hv_lower)
    if sigma_floor > 0.0:
        hv_linear_std = np.maximum(hv_linear_std, float(sigma_floor))
    return hv_median, std_log, hv_lower, hv_upper, hv_linear_std


def find_primary_peak(
    frequency_hz: NDArray[np.floating],
    hv_curve: NDArray[np.floating],
    *,
    search_range_hz: tuple[float | None, float | None] = (None, None),
) -> tuple[float, float]:
    """Return ``(peak_frequency_hz, peak_amplitude)`` of the maximum within the search range."""
    freq = np.asarray(frequency_hz, dtype=np.float64)
    amp = np.asarray(hv_curve, dtype=np.float64)
    if freq.ndim != 1 or amp.ndim != 1 or freq.size != amp.size or freq.size == 0:
        raise ValueError("frequency_hz and hv_curve must be non-empty 1D arrays of equal length.")

    mask = np.isfinite(freq) & np.isfinite(amp)
    f_lo, f_hi = search_range_hz
    if f_lo is not None:
        mask &= freq >= float(f_lo)
    if f_hi is not None:
        mask &= freq <= float(f_hi)
    if not np.any(mask):
        return (float("nan"), float("nan"))

    idx_sub = int(np.argmax(amp[mask]))
    sub_freq = freq[mask]
    sub_amp = amp[mask]
    return (float(sub_freq[idx_sub]), float(sub_amp[idx_sub]))


def aggregate_daily_hvsr(
    station: StationRecord,
    daily_results: Sequence[DailyHVSRResult],
    *,
    horizontal_definition: HorizontalDefinition,
    method: str,
    aggregation: str,
    sigma_floor: float = 0.0,
    peak_search_range_hz: tuple[float | None, float | None] = (None, None),
) -> StationHVSRResult:
    """Aggregate per-day HVSR results into a single station-level curve and uncertainty.

    Parameters
    ----------
    aggregation : ``"daily"`` | ``"window"``
        - ``"daily"``: two-level lognormal aggregation across valid daily
          median curves. If only 1 valid day exists, falls back to that day's
          intra-day ``hv_log_std`` so uncertainties remain non-zero.
        - ``"window"``: pools all valid per-window H/V curves across days and
          computes lognormal statistics over the combined window ensemble.
    """
    if not daily_results:
        raise ValueError(f"No daily HVSR records supplied for station {station.seed_id}.")

    valid_days = [d for d in daily_results if d.is_valid]
    if not valid_days:
        reasons = sorted({d.skipped_reason or "no_valid_windows" for d in daily_results})
        raise ValueError(
            f"Station {station.seed_id} has 0 valid days out of {len(daily_results)} attempted "
            f"(reasons: {', '.join(reasons)})."
        )

    freq_hz = np.array(valid_days[0].frequency_hz, dtype=np.float64, copy=True)
    for d in valid_days[1:]:
        if d.frequency_hz.shape != freq_hz.shape or not np.allclose(d.frequency_hz, freq_hz, rtol=1e-7, atol=0.0):
            raise ValueError(
                f"Station {station.seed_id}: frequency grid mismatch on {d.utc_date}."
            )

    n_freq = freq_hz.size
    n_days_all = len(daily_results)
    daily_dates = tuple(d.utc_date for d in daily_results)
    daily_hv_median = np.full((n_days_all, n_freq), np.nan, dtype=np.float64)
    daily_hv_log_std = np.full((n_days_all, n_freq), np.nan, dtype=np.float64)
    daily_n_total = np.zeros(n_days_all, dtype=np.int64)
    daily_n_valid = np.zeros(n_days_all, dtype=np.int64)

    for idx, d in enumerate(daily_results):
        daily_n_total[idx] = int(d.n_windows_total)
        daily_n_valid[idx] = int(d.n_windows_valid)
        if d.is_valid:
            daily_hv_median[idx] = d.hv_median
            daily_hv_log_std[idx] = d.hv_log_std

    if aggregation == "daily":
        stacked = np.vstack([d.hv_median for d in valid_days])
        if len(valid_days) >= 2:
            hv_median, hv_log_std, hv_lower, hv_upper, hv_linear_std = lognormal_curve_stats(
                stacked, sigma_floor=sigma_floor
            )
            sigma_source = "inter_day_lognormal"
        else:
            only = valid_days[0]
            hv_median = np.array(only.hv_median, dtype=np.float64, copy=True)
            hv_log_std = np.array(only.hv_log_std, dtype=np.float64, copy=True)
            hv_lower = hv_median * np.exp(-hv_log_std)
            hv_upper = hv_median * np.exp(hv_log_std)
            hv_linear_std = 0.5 * (hv_upper - hv_lower)
            if sigma_floor > 0.0:
                hv_linear_std = np.maximum(hv_linear_std, float(sigma_floor))
            sigma_source = "intra_day_fallback"
    elif aggregation == "window":
        pools = [d.window_amplitudes for d in valid_days if d.window_amplitudes is not None and d.window_amplitudes.size > 0]
        if not pools:
            raise ValueError(
                f"Station {station.seed_id}: aggregation='window' requires per-window amplitudes."
            )
        all_windows = np.vstack(pools)
        hv_median, hv_log_std, hv_lower, hv_upper, hv_linear_std = lognormal_curve_stats(
            all_windows, sigma_floor=sigma_floor
        )
        sigma_source = "pooled_window_lognormal"
    else:
        raise ValueError(f"Unsupported aggregation mode: {aggregation!r}.")

    peak_f, peak_a = find_primary_peak(freq_hz, hv_median, search_range_hz=peak_search_range_hz)
    channels: Station3CChannels | None = next((d.channels for d in valid_days if d.channels is not None), None)
    fingerprints = sorted({d.input_fingerprint for d in valid_days if d.input_fingerprint})
    combined_fp = fingerprints[0] if len(fingerprints) == 1 else f"multi:{len(fingerprints)}"

    return StationHVSRResult(
        station=station,
        channels=channels,
        frequency_hz=freq_hz,
        period_s=1.0 / freq_hz,
        hv_median=hv_median,
        hv_log_std=hv_log_std,
        hv_linear_std=hv_linear_std,
        hv_lower_1sigma=hv_lower,
        hv_upper_1sigma=hv_upper,
        daily_dates=daily_dates,
        daily_hv_median=daily_hv_median,
        daily_hv_log_std=daily_hv_log_std,
        daily_n_windows_total=daily_n_total,
        daily_n_windows_valid=daily_n_valid,
        n_days_attempted=n_days_all,
        n_days_valid=len(valid_days),
        n_windows_total=int(np.sum(daily_n_total)),
        n_windows_valid=int(np.sum(daily_n_valid)),
        peak_frequency_hz=peak_f,
        peak_amplitude=peak_a,
        horizontal_definition=HorizontalDefinition(horizontal_definition),
        method=method,
        aggregation=aggregation,
        sigma_source=sigma_source,
        input_fingerprint=combined_fp,
    )


def hvsr_to_period_table(
    frequency_hz: NDArray[np.floating],
    hv_median: NDArray[np.floating],
    hv_linear_std: NDArray[np.floating],
    *,
    freq_min_hz: float | None = None,
    freq_max_hz: float | None = None,
    sigma_floor: float = 0.0,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Convert frequency-domain HVSR to ascending-period ``(period_s, hv, sigma)`` arrays.

    The returned arrays match the contract of ``seisforge.inv.io.read_hv_dat``:
    strictly positive finite periods sorted in ascending order, positive H/V
    values, and strictly positive uncertainties.
    """
    freq = np.asarray(frequency_hz, dtype=np.float64)
    hv = np.asarray(hv_median, dtype=np.float64)
    sigma = np.asarray(hv_linear_std, dtype=np.float64)
    if not (freq.ndim == hv.ndim == sigma.ndim == 1 and freq.size == hv.size == sigma.size):
        raise ValueError("frequency_hz, hv_median, and hv_linear_std must be 1D arrays of equal length.")

    mask = np.isfinite(freq) & (freq > 0.0) & np.isfinite(hv) & (hv > 0.0) & np.isfinite(sigma)
    if freq_min_hz is not None:
        mask &= freq >= float(freq_min_hz)
    if freq_max_hz is not None:
        mask &= freq <= float(freq_max_hz)
    if not np.any(mask):
        raise ValueError("No valid frequency points remain for period-table export.")

    periods = 1.0 / freq[mask]
    hv_sel = hv[mask]
    sigma_sel = np.maximum(sigma[mask], float(sigma_floor))
    if np.any(sigma_sel <= 0.0):
        raise ValueError(
            "Inversion .dat export requires strictly positive uncertainties; "
            "provide multiple valid days/windows or set sigma_floor > 0."
        )

    order = np.argsort(periods)
    return periods[order], hv_sel[order], sigma_sel[order]
