"""Adapter wrapping the external ``hvsrpy`` package for 3-component HVSR measurement.

``hvsrpy`` is an optional runtime dependency (installed via
``pip install 'seisforge[hvsr]'``). This module translates SeisForge's
validated data contracts and physical conventions (in particular
:class:`~seisforge.hvsr.models.HorizontalDefinition`) to ``hvsrpy``'s API and
normalizes the outputs back into SeisForge models.

Horizontal-component mapping
----------------------------
- :attr:`HorizontalDefinition.SUM` (``sqrt((P_N + P_E) / P_Z)``):
  - ``method="traditional"`` -> ``method_to_combine_horizontals="total_horizontal_energy"``
  - ``method="diffuse_field"`` -> native ``hvsrpy`` diffuse-field formula
- :attr:`HorizontalDefinition.MEAN` (``sqrt((P_N + P_E) / (2 * P_Z))``):
  - ``method="traditional"`` -> ``method_to_combine_horizontals="quadratic_mean"``
  - ``method="diffuse_field"`` -> native ``hvsrpy`` diffuse-field curve divided
    by ``sqrt(2)``
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from seisforge.hvsr.models import HorizontalDefinition

from .config import HVSRProcessingConfig
from .core import find_primary_peak, lognormal_curve_stats
from .models import Contiguous3CSegment, DailyHVSRResult, Station3CChannels

__all__ = [
    "HvsrpyUnavailableError",
    "horizontal_definition_to_hvsrpy",
    "hvsrpy_available",
    "hvsrpy_version",
    "measure_segments_with_hvsrpy",
]

_SQRT_2 = float(np.sqrt(2.0))


class HvsrpyUnavailableError(RuntimeError):
    """Raised when ``hvsrpy`` is required but not installed in the active environment."""


def _import_hvsrpy() -> Any:
    try:
        import hvsrpy  # type: ignore[import-untyped]
    except ImportError as exc:
        raise HvsrpyUnavailableError(
            "The optional dependency 'hvsrpy' is required for HVSR measurement. "
            "Install it with `pip install \"seisforge[hvsr]\"` or `pip install hvsrpy`."
        ) from exc
    return hvsrpy


def hvsrpy_available() -> bool:
    """Return True if ``hvsrpy`` can be imported in the current environment."""
    try:
        _import_hvsrpy()
    except HvsrpyUnavailableError:
        return False
    return True


def hvsrpy_version() -> str:
    """Return the installed ``hvsrpy`` version string, or ``"not installed"``."""
    try:
        hvsrpy = _import_hvsrpy()
    except HvsrpyUnavailableError:
        return "not installed"
    return str(getattr(hvsrpy, "__version__", "unknown"))


def horizontal_definition_to_hvsrpy(horizontal_definition: HorizontalDefinition | str) -> str:
    """Map SeisForge's :class:`HorizontalDefinition` to ``hvsrpy``'s combining method."""
    hdef = HorizontalDefinition(horizontal_definition)
    if hdef is HorizontalDefinition.SUM:
        return "total_horizontal_energy"
    if hdef is HorizontalDefinition.MEAN:
        return "quadratic_mean"
    raise ValueError(f"Unsupported horizontal_definition: {horizontal_definition!r}.")


def measure_segments_with_hvsrpy(
    segments: Sequence[Contiguous3CSegment],
    processing: HVSRProcessingConfig,
    *,
    utc_date: str,
    channels: Station3CChannels | None = None,
    input_fingerprint: str = "",
    keep_window_amplitudes: bool = False,
) -> DailyHVSRResult:
    """Run ``hvsrpy`` preprocessing, window QC, and HVSR computation on one day's 3C segments."""
    hvsrpy = _import_hvsrpy()
    freq_grid = np.geomspace(
        processing.freq_min_hz,
        processing.freq_max_hz,
        processing.n_frequencies,
        dtype=np.float64,
    )

    if not segments:
        return _skipped_daily_result(
            utc_date=utc_date,
            frequency_hz=freq_grid,
            channels=channels,
            input_fingerprint=input_fingerprint,
            reason="no_contiguous_segments",
        )

    records = [
        hvsrpy.SeismicRecording3C(
            ns=hvsrpy.TimeSeries(np.array(seg.ns, dtype=np.float64, copy=True), seg.dt_s),
            ew=hvsrpy.TimeSeries(np.array(seg.ew, dtype=np.float64, copy=True), seg.dt_s),
            vt=hvsrpy.TimeSeries(np.array(seg.vt, dtype=np.float64, copy=True), seg.dt_s),
            degrees_from_north=0.0,
            meta={"utc_date": utc_date, "start_epoch_s": seg.start_epoch_s},
        )
        for seg in segments
    ]

    pre_settings = hvsrpy.HvsrPreProcessingSettings()
    pre_settings.detrend = processing.detrend
    pre_settings.window_length_in_seconds = float(processing.window_length_s)
    pre_settings.orient_to_degrees_from_north = 0.0
    pre_settings.filter_corner_frequencies_in_hz = [
        processing.filter_corner_hz[0],
        processing.filter_corner_hz[1],
    ]

    windows = hvsrpy.preprocess(records, pre_settings)
    n_windows_total = len(windows)
    if n_windows_total == 0:
        return _skipped_daily_result(
            utc_date=utc_date,
            frequency_hz=freq_grid,
            channels=channels,
            input_fingerprint=input_fingerprint,
            reason="no_windows_after_preprocess",
        )

    # Drop dead/flat-zero or non-finite windows that would produce 0/0 or Inf H/V.
    windows = [
        w
        for w in windows
        if (
            np.all(np.isfinite(w.ns.amplitude))
            and np.all(np.isfinite(w.ew.amplitude))
            and np.all(np.isfinite(w.vt.amplitude))
            and np.any(w.vt.amplitude != 0.0)
            and (np.any(w.ns.amplitude != 0.0) or np.any(w.ew.amplitude != 0.0))
        )
    ]
    if len(windows) == 0:
        return _skipped_daily_result(
            utc_date=utc_date,
            frequency_hz=freq_grid,
            channels=channels,
            input_fingerprint=input_fingerprint,
            n_windows_total=n_windows_total,
            reason="all_windows_flat_or_nonfinite",
        )

    if processing.sta_lta_enabled:
        windows = hvsrpy.sta_lta_window_rejection(
            windows,
            sta_seconds=processing.sta_s,
            lta_seconds=processing.lta_s,
            min_sta_lta_ratio=processing.min_sta_lta_ratio,
            max_sta_lta_ratio=processing.max_sta_lta_ratio,
        )
        if len(windows) == 0:
            return _skipped_daily_result(
                utc_date=utc_date,
                frequency_hz=freq_grid,
                channels=channels,
                input_fingerprint=input_fingerprint,
                n_windows_total=n_windows_total,
                reason="all_windows_rejected_sta_lta",
            )

    smoothing = {
        "operator": processing.smoothing_operator,
        "bandwidth": float(processing.smoothing_bandwidth),
        "center_frequencies_in_hz": freq_grid,
    }

    if processing.method == "traditional":
        proc_settings = hvsrpy.HvsrTraditionalProcessingSettings()
        proc_settings.window_type_and_width = [processing.taper_type, float(processing.taper_width)]
        proc_settings.smoothing = smoothing
        proc_settings.method_to_combine_horizontals = horizontal_definition_to_hvsrpy(
            processing.horizontal_definition
        )
        hvsr = hvsrpy.process(windows, proc_settings)

        if processing.fdwra_enabled and len(windows) >= 3:
            hvsrpy.frequency_domain_window_rejection(
                hvsr,
                n=float(processing.fdwra_n),
                max_iterations=int(processing.fdwra_max_iterations),
                distribution_fn="lognormal",
                distribution_mc="lognormal",
                search_range_in_hz=processing.fdwra_search_range_hz,
            )

        valid_mask = np.asarray(hvsr.valid_window_boolean_mask, dtype=bool)
        n_windows_valid = int(np.count_nonzero(valid_mask))
        if n_windows_valid < processing.min_windows_per_day:
            return _skipped_daily_result(
                utc_date=utc_date,
                frequency_hz=freq_grid,
                channels=channels,
                input_fingerprint=input_fingerprint,
                n_windows_total=n_windows_total,
                n_windows_valid=n_windows_valid,
                reason=f"too_few_valid_windows({n_windows_valid}<{processing.min_windows_per_day})",
            )

        valid_amps = np.asarray(hvsr.amplitude[valid_mask], dtype=np.float64)
        hv_median, hv_log_std, _, _, _ = lognormal_curve_stats(valid_amps)
        freq_out = np.asarray(hvsr.frequency, dtype=np.float64)
        peak_f, peak_a = find_primary_peak(
            freq_out,
            hv_median,
            search_range_hz=processing.fdwra_search_range_hz,
        )
        return DailyHVSRResult(
            utc_date=utc_date,
            frequency_hz=freq_out,
            hv_median=hv_median,
            hv_log_std=hv_log_std,
            n_windows_total=n_windows_total,
            n_windows_valid=n_windows_valid,
            peak_frequency_hz=peak_f,
            peak_amplitude=peak_a,
            window_amplitudes=valid_amps if keep_window_amplitudes else None,
            channels=channels,
            input_fingerprint=input_fingerprint,
        )

    if processing.method == "diffuse_field":
        n_windows_valid = len(windows)
        if n_windows_valid < processing.min_windows_per_day:
            return _skipped_daily_result(
                utc_date=utc_date,
                frequency_hz=freq_grid,
                channels=channels,
                input_fingerprint=input_fingerprint,
                n_windows_total=n_windows_total,
                n_windows_valid=n_windows_valid,
                reason=f"too_few_valid_windows({n_windows_valid}<{processing.min_windows_per_day})",
            )

        proc_settings = hvsrpy.HvsrDiffuseFieldProcessingSettings()
        proc_settings.window_type_and_width = [processing.taper_type, float(processing.taper_width)]
        proc_settings.smoothing = smoothing
        hvsr = hvsrpy.process(windows, proc_settings)

        freq_out = np.asarray(hvsr.frequency, dtype=np.float64)
        hv_curve = np.asarray(hvsr.amplitude, dtype=np.float64).reshape(-1)
        if processing.horizontal_definition is HorizontalDefinition.MEAN:
            hv_curve = hv_curve / _SQRT_2
        hv_log_std = np.zeros_like(hv_curve)
        peak_f, peak_a = find_primary_peak(
            freq_out,
            hv_curve,
            search_range_hz=processing.fdwra_search_range_hz,
        )
        return DailyHVSRResult(
            utc_date=utc_date,
            frequency_hz=freq_out,
            hv_median=hv_curve,
            hv_log_std=hv_log_std,
            n_windows_total=n_windows_total,
            n_windows_valid=n_windows_valid,
            peak_frequency_hz=peak_f,
            peak_amplitude=peak_a,
            window_amplitudes=None,
            channels=channels,
            input_fingerprint=input_fingerprint,
        )

    raise ValueError(f"Unsupported HVSR processing method: {processing.method!r}.")


def _skipped_daily_result(
    *,
    utc_date: str,
    frequency_hz: np.ndarray,
    channels: Station3CChannels | None,
    input_fingerprint: str,
    reason: str,
    n_windows_total: int = 0,
    n_windows_valid: int = 0,
) -> DailyHVSRResult:
    nan_curve = np.full(frequency_hz.shape, np.nan, dtype=np.float64)
    return DailyHVSRResult(
        utc_date=utc_date,
        frequency_hz=frequency_hz,
        hv_median=nan_curve,
        hv_log_std=nan_curve.copy(),
        n_windows_total=int(n_windows_total),
        n_windows_valid=int(n_windows_valid),
        peak_frequency_hz=float("nan"),
        peak_amplitude=float("nan"),
        window_amplitudes=None,
        channels=channels,
        input_fingerprint=input_fingerprint,
        skipped_reason=reason,
    )
