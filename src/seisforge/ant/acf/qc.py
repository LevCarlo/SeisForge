"""Temporal stability and narrowband cultural-noise QC for single-station ACFs."""

from __future__ import annotations

import numpy as np
from scipy.fft import rfft

from .models import ACFStabilityReport

__all__ = ["evaluate_acf_stability"]


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(a0, b0) / denom)


def evaluate_acf_stability(
    daily_acfs: np.ndarray,
    *,
    day_mask: np.ndarray | None = None,
    lag_s: np.ndarray | None = None,
    analysis_window_s: tuple[float, float] | None = None,
) -> ACFStabilityReport:
    """Evaluate day-to-day stability, day-vs-night consistency, and monochromaticity.

    Parameters
    ----------
    daily_acfs : ndarray, shape (n_subsets, n_lags)
        Daily (or sub-daily) autocorrelation traces for one station/component.
    day_mask : ndarray of bool, shape (n_subsets,), optional
        Optional boolean mask separating daytime (True) from nighttime (False)
        subsets to check for diurnal anthropogenic noise bias.
    lag_s : ndarray, shape (n_lags,), optional
        Lag axis in seconds (required when ``analysis_window_s`` is given).
    analysis_window_s : tuple of (float, float), optional
        Optional lag window ``(t_min, t_max)`` over which stability correlations
        and spectral monochromaticity are evaluated (excluding the zero-lag lobe).
    """
    traces = np.asarray(daily_acfs, dtype=np.float64)
    if traces.ndim != 2 or traces.shape[1] < 2:
        raise ValueError("daily_acfs must be 2-D with shape (n_subsets, n_lags >= 2).")

    if analysis_window_s is not None:
        if lag_s is None:
            raise ValueError("lag_s is required when analysis_window_s is provided.")
        lags = np.asarray(lag_s, dtype=np.float64)
        if lags.ndim != 1 or len(lags) != traces.shape[1]:
            raise ValueError("lag_s length must match daily_acfs.shape[1].")
        t0, t1 = float(analysis_window_s[0]), float(analysis_window_s[1])
        win_mask = (lags >= t0) & (lags <= t1)
        if np.sum(win_mask) < 2:
            raise ValueError("analysis_window_s selects fewer than 2 lag samples.")
        traces = traces[:, win_mask]

    valid = np.any(traces != 0.0, axis=1) & np.all(np.isfinite(traces), axis=1)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return ACFStabilityReport(
            n_days_valid=0,
            median_daily_corr=0.0,
            day_night_corr=None,
            monochromatic_peak_ratio=0.0,
        )

    valid_traces = traces[valid]
    full_stack = np.mean(valid_traces, axis=0)
    corrs = np.array([_pearson_corr(row, full_stack) for row in valid_traces], dtype=np.float64)
    median_corr = float(np.median(corrs))

    day_night_corr: float | None = None
    if day_mask is not None:
        dm = np.asarray(day_mask, dtype=bool)
        if dm.ndim != 1 or len(dm) != traces.shape[0]:
            raise ValueError("day_mask must be 1-D with length equal to daily_acfs.shape[0].")
        day_rows = traces[valid & dm]
        night_rows = traces[valid & (~dm)]
        if len(day_rows) > 0 and len(night_rows) > 0:
            day_night_corr = _pearson_corr(
                np.mean(day_rows, axis=0),
                np.mean(night_rows, axis=0),
            )

    psd = np.abs(rfft(full_stack - np.mean(full_stack))) ** 2
    med_psd = float(np.median(psd))
    peak_ratio = float(np.max(psd) / med_psd) if med_psd > 0.0 else 0.0

    return ACFStabilityReport(
        n_days_valid=n_valid,
        median_daily_corr=median_corr,
        day_night_corr=day_night_corr,
        monochromatic_peak_ratio=peak_ratio,
    )
