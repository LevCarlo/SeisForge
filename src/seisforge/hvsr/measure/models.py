"""Immutable data contracts for SDS-based HVSR measurement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from seisforge.ant.ccf.config import StationRecord
from seisforge.hvsr.models import HorizontalDefinition

__all__ = [
    "Contiguous3CSegment",
    "DailyHVSRResult",
    "Day3CData",
    "Station3CChannels",
    "StationHVSRResult",
]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Station3CChannels:
    """Resolved 3-component SEED channel codes for one station."""

    ns: str
    ew: str
    vt: str

    @property
    def as_tuple(self) -> tuple[str, str, str]:
        return (self.ns, self.ew, self.vt)

    @property
    def label(self) -> str:
        return f"{self.ns}/{self.ew}/{self.vt}"


@dataclass(frozen=True)
class Contiguous3CSegment:
    """One gap-free 3-component waveform segment ready for ``hvsrpy``."""

    ns: FloatArray
    ew: FloatArray
    vt: FloatArray
    dt_s: float
    start_epoch_s: float

    @property
    def n_samples(self) -> int:
        return int(self.vt.size)

    @property
    def duration_s(self) -> float:
        return float(self.vt.size) * self.dt_s


@dataclass(frozen=True)
class Day3CData:
    """One UTC day of gap-free 3C waveform segments for a single station."""

    utc_date: str
    station: StationRecord
    channels: Station3CChannels | None
    segments: tuple[Contiguous3CSegment, ...]
    sampling_rate_hz: float
    input_fingerprint: str
    missing_reason: str | None = None


@dataclass(frozen=True)
class DailyHVSRResult:
    """HVSR measurement summary for one station on one UTC day."""

    utc_date: str
    frequency_hz: FloatArray
    hv_median: FloatArray
    hv_log_std: FloatArray
    n_windows_total: int
    n_windows_valid: int
    peak_frequency_hz: float
    peak_amplitude: float
    window_amplitudes: FloatArray | None = None
    channels: Station3CChannels | None = None
    input_fingerprint: str = ""
    skipped_reason: str | None = None

    @property
    def is_valid(self) -> bool:
        return self.skipped_reason is None and self.n_windows_valid > 0


@dataclass(frozen=True)
class StationHVSRResult:
    """Multi-day aggregated HVSR measurement for a single station."""

    station: StationRecord
    channels: Station3CChannels | None
    frequency_hz: FloatArray
    period_s: FloatArray
    hv_median: FloatArray
    hv_log_std: FloatArray
    hv_linear_std: FloatArray
    hv_lower_1sigma: FloatArray
    hv_upper_1sigma: FloatArray
    daily_dates: tuple[str, ...]
    daily_hv_median: FloatArray
    daily_hv_log_std: FloatArray
    daily_n_windows_total: NDArray[np.int64]
    daily_n_windows_valid: NDArray[np.int64]
    n_days_attempted: int
    n_days_valid: int
    n_windows_total: int
    n_windows_valid: int
    peak_frequency_hz: float
    peak_amplitude: float
    horizontal_definition: HorizontalDefinition
    method: str
    aggregation: str
    sigma_source: str
    input_fingerprint: str
