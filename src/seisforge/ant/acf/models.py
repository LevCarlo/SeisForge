"""Validated immutable domain models for single-station ambient-noise autocorrelation (ACF)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from seisforge.ant.ccf.models import (
    CC_TYPES,
    WHITEN_MODES,
    BandpassSpec,
    WhitenSpec,
)

__all__ = [
    "ACF_COMPONENTS",
    "PICK_POLARITIES",
    "ACFProcessingConfig",
    "ACFStabilityReport",
    "DailyACFResult",
    "TWTTPick",
]

ACF_COMPONENTS = ("ZZ", "EE", "NN", "HH")
PICK_POLARITIES = ("positive", "negative", "envelope")


def _readonly_array(array: np.ndarray, *, dtype: np.dtype | type) -> np.ndarray:
    arr = np.array(array, dtype=dtype, copy=True)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class ACFProcessingConfig:
    """Processing parameters for single-station ambient-noise autocorrelation.

    Parameters
    ----------
    sampling_rate_hz : float
        Uniform sampling rate in Hz.
    window_length_s : float
        Analysis window length in seconds.
    window_step_s : float
        Step between consecutive windows in seconds.
    max_lag_s : float
        Maximum non-negative lag kept in seconds.
    lag_guard_s : float, optional
        Extra linear-correlation guard band in seconds (default: 0.0).
    cc_type : {"cc", "pcc2"}, optional
        Linear cross-correlation (``"cc"``) or phase autocorrelation
        (``"pcc2"``, Schimmel 1999; Ventosa et al. 2019).
    bandpass : BandpassSpec, optional
        Optional zero-phase Butterworth bandpass before whitening.
    whiten : WhitenSpec, optional
        Optional running-mean spectral whitening. ``smooth_half_width_hz`` must
        be strictly positive for autocorrelation (bin-by-bin whitening turns an
        autocorrelation into a zero-lag delta pulse).
    whiten_mode : {"vector_norm", "classic"}, optional
        Spectral whitening denominator rule (shared with ``ant.ccf``).
    ram_half_width_s : float, optional
        Optional continuous running-absolute-mean temporal normalization
        half-width in seconds.
    taper_fraction : float, optional
        Tukey taper fraction at each window end in ``[0, 0.5]`` (assumed
        default: 0.05).
    target_twtt_max_s : float, optional
        Maximum target interface two-way travel time in seconds. When provided
        together with ``whiten``, enforces
        ``2 * whiten.smooth_half_width_hz >= min_whiten_bandwidth_factor / target_twtt_max_s``.
    min_whiten_bandwidth_factor : float, optional
        Minimum ratio between full spectral smoothing width and reflection
        spectral modulation period ``1 / target_twtt_max_s`` (assumed default:
        3.0, following Romero & Schimmel 2018 bandwidth considerations).
    """

    sampling_rate_hz: float
    window_length_s: float
    window_step_s: float
    max_lag_s: float
    lag_guard_s: float = 0.0
    cc_type: str = "pcc2"
    bandpass: BandpassSpec | None = None
    whiten: WhitenSpec | None = None
    whiten_mode: str = "vector_norm"
    ram_half_width_s: float | None = None
    taper_fraction: float = 0.05
    target_twtt_max_s: float | None = None
    min_whiten_bandwidth_factor: float = 3.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.sampling_rate_hz) or self.sampling_rate_hz <= 0.0:
            raise ValueError("sampling_rate_hz must be finite and positive.")
        if not np.isfinite(self.window_length_s) or self.window_length_s <= 0.0:
            raise ValueError("window_length_s must be finite and positive.")
        if not np.isfinite(self.window_step_s) or self.window_step_s <= 0.0:
            raise ValueError("window_step_s must be finite and positive.")
        if not np.isfinite(self.max_lag_s) or self.max_lag_s <= 0.0:
            raise ValueError("max_lag_s must be finite and positive.")
        if not np.isfinite(self.lag_guard_s) or self.lag_guard_s < 0.0:
            raise ValueError("lag_guard_s must be finite and non-negative.")
        if self.cc_type not in CC_TYPES:
            raise ValueError(f"cc_type must be one of {CC_TYPES}, got {self.cc_type!r}.")
        if self.whiten_mode not in WHITEN_MODES:
            raise ValueError(
                f"whiten_mode must be one of {WHITEN_MODES}, got {self.whiten_mode!r}."
            )
        if self.ram_half_width_s is not None and (
            not np.isfinite(self.ram_half_width_s) or self.ram_half_width_s <= 0.0
        ):
            raise ValueError("ram_half_width_s must be finite and positive when provided.")
        if not np.isfinite(self.taper_fraction) or not (0.0 <= self.taper_fraction <= 0.5):
            raise ValueError("taper_fraction must lie in [0.0, 0.5].")
        if self.target_twtt_max_s is not None and (
            not np.isfinite(self.target_twtt_max_s) or self.target_twtt_max_s <= 0.0
        ):
            raise ValueError("target_twtt_max_s must be finite and positive when provided.")
        if (
            not np.isfinite(self.min_whiten_bandwidth_factor)
            or self.min_whiten_bandwidth_factor <= 0.0
        ):
            raise ValueError("min_whiten_bandwidth_factor must be finite and positive.")


@dataclass(frozen=True)
class DailyACFResult:
    """One UTC day of single-station autocorrelations for a single component."""

    station_ids: tuple[str, ...]
    component: str
    lag_s: np.ndarray
    acf: np.ndarray
    n_windows: np.ndarray
    sampling_rate_hz: float
    cc_type: str

    def __post_init__(self) -> None:
        if self.component not in ACF_COMPONENTS:
            raise ValueError(
                f"component must be one of {ACF_COMPONENTS}, got {self.component!r}."
            )
        if self.cc_type not in CC_TYPES:
            raise ValueError(f"cc_type must be one of {CC_TYPES}, got {self.cc_type!r}.")
        lag = _readonly_array(self.lag_s, dtype=np.float64)
        acf = _readonly_array(self.acf, dtype=np.float64)
        n_win = _readonly_array(self.n_windows, dtype=np.int64)
        if lag.ndim != 1 or len(lag) == 0:
            raise ValueError("lag_s must be a non-empty 1-D array.")
        if acf.ndim != 2 or acf.shape != (len(self.station_ids), len(lag)):
            raise ValueError("acf shape must be (n_stations, n_lags).")
        if n_win.ndim != 1 or len(n_win) != len(self.station_ids):
            raise ValueError("n_windows must have length n_stations.")
        object.__setattr__(self, "station_ids", tuple(self.station_ids))
        object.__setattr__(self, "lag_s", lag)
        object.__setattr__(self, "acf", acf)
        object.__setattr__(self, "n_windows", n_win)


@dataclass(frozen=True)
class TWTTPick:
    """Two-way travel time pick extracted from a stacked autocorrelation trace."""

    phase: str
    twtt_s: float
    sigma_s: float
    amplitude: float
    polarity: str
    snr: float
    window_s: tuple[float, float]

    def __post_init__(self) -> None:
        phase = str(self.phase).upper()
        if phase not in {"P", "S"}:
            raise ValueError(f"phase must be 'P' or 'S', got {self.phase!r}.")
        if self.polarity not in PICK_POLARITIES:
            raise ValueError(
                f"polarity must be one of {PICK_POLARITIES}, got {self.polarity!r}."
            )
        if not np.isfinite(self.twtt_s) or self.twtt_s <= 0.0:
            raise ValueError("twtt_s must be finite and positive.")
        if not np.isfinite(self.sigma_s) or self.sigma_s < 0.0:
            raise ValueError("sigma_s must be finite and non-negative.")
        object.__setattr__(self, "phase", phase)


@dataclass(frozen=True)
class ACFStabilityReport:
    """Temporal stability and narrowband-artifact QC metrics for daily ACFs."""

    n_days_valid: int
    median_daily_corr: float
    day_night_corr: float | None
    monochromatic_peak_ratio: float
