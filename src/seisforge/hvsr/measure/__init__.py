"""SDS-to-``hvsrpy`` 3-component HVSR measurement subpackage."""

from .adapter import (
    HvsrpyUnavailableError,
    horizontal_definition_to_hvsrpy,
    hvsrpy_available,
    hvsrpy_version,
    measure_segments_with_hvsrpy,
)
from .config import (
    HVSRInputConfig,
    HVSRMeasureConfig,
    HVSROutputConfig,
    HVSRProcessingConfig,
    HVSRRunConfig,
    load_hvsr_measure_config,
)
from .core import (
    aggregate_daily_hvsr,
    extract_contiguous_3c_segments,
    find_primary_peak,
    hvsr_to_period_table,
    lognormal_curve_stats,
)
from .driver import HVSRMeasureRunSummary, measure_station_hvsr, run_hvsr_measure
from .io import (
    read_sds_station_day_3c,
    resolve_station_3c_channels,
    station_hvsr_to_xarray,
    write_hvsr_inv_dat,
    write_hvsr_summary_csv,
    write_station_hvsr_netcdf,
)
from .models import (
    Contiguous3CSegment,
    DailyHVSRResult,
    Day3CData,
    Station3CChannels,
    StationHVSRResult,
)

__all__ = [
    "Contiguous3CSegment",
    "DailyHVSRResult",
    "Day3CData",
    "HVSRInputConfig",
    "HVSRMeasureConfig",
    "HVSRMeasureRunSummary",
    "HVSROutputConfig",
    "HVSRProcessingConfig",
    "HVSRRunConfig",
    "HvsrpyUnavailableError",
    "Station3CChannels",
    "StationHVSRResult",
    "aggregate_daily_hvsr",
    "extract_contiguous_3c_segments",
    "find_primary_peak",
    "horizontal_definition_to_hvsrpy",
    "hvsr_to_period_table",
    "hvsrpy_available",
    "hvsrpy_version",
    "load_hvsr_measure_config",
    "lognormal_curve_stats",
    "measure_segments_with_hvsrpy",
    "measure_station_hvsr",
    "read_sds_station_day_3c",
    "resolve_station_3c_channels",
    "run_hvsr_measure",
    "station_hvsr_to_xarray",
    "write_hvsr_inv_dat",
    "write_hvsr_summary_csv",
    "write_station_hvsr_netcdf",
]
