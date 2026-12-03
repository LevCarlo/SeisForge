"""Single-station multi-component ambient-noise autocorrelation (ACF) tools."""

from .core import (
    apply_zero_lag_taper,
    bootstrap_twtt_uncertainty,
    combine_horizontal_acf,
    correlate_autocorr_day,
    pick_twtt_in_window,
    subtract_array_mean_trace,
    validate_acf_whiten_spec,
)
from .driver import (
    ACFArrayResult,
    acf_result_to_xarray,
    resolve_component_stations,
    run_sds_acf,
    stack_daily_acfs,
)
from .models import (
    ACF_COMPONENTS,
    PICK_POLARITIES,
    ACFProcessingConfig,
    ACFStabilityReport,
    DailyACFResult,
    TWTTPick,
)
from .qc import evaluate_acf_stability
from .synthetic import (
    ReflectivityACFResult,
    layered_reflectivity_spectrum,
    synthetic_reflectivity_acf,
)

__all__ = [
    "ACF_COMPONENTS",
    "PICK_POLARITIES",
    "ACFArrayResult",
    "ACFProcessingConfig",
    "ACFStabilityReport",
    "DailyACFResult",
    "ReflectivityACFResult",
    "TWTTPick",
    "acf_result_to_xarray",
    "apply_zero_lag_taper",
    "bootstrap_twtt_uncertainty",
    "combine_horizontal_acf",
    "correlate_autocorr_day",
    "evaluate_acf_stability",
    "layered_reflectivity_spectrum",
    "pick_twtt_in_window",
    "resolve_component_stations",
    "run_sds_acf",
    "stack_daily_acfs",
    "subtract_array_mean_trace",
    "synthetic_reflectivity_acf",
    "validate_acf_whiten_spec",
]
