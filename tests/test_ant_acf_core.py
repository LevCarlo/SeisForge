"""Independent numerical checks for single-station ambient-noise autocorrelation (ACF)."""

from __future__ import annotations

import numpy as np
import pytest

from seisforge.ant.acf import (
    apply_zero_lag_taper,
    bootstrap_twtt_uncertainty,
    combine_horizontal_acf,
    correlate_autocorr_day,
    evaluate_acf_stability,
    pick_twtt_in_window,
    subtract_array_mean_trace,
    validate_acf_whiten_spec,
)
from seisforge.ant.ccf.models import BandpassSpec, WhitenSpec


def _synthetic_transmission_noise(
    *,
    n_samples: int,
    fs_hz: float,
    twtt_s: float,
    reflectivity: float = 0.45,
    seed: int = 0,
) -> np.ndarray:
    """Convolve broadband random noise with a 1D layered reverberation series."""
    rng = np.random.default_rng(seed)
    source = rng.standard_normal(n_samples)
    lag_samples = int(round(twtt_s * fs_hz))
    # Transmission series: direct + first bounce (-R) or (+R) depending on sign convention.
    # Its autocorrelation has a peak of sign(reflectivity) at lag = twtt_s.
    impulse = np.zeros(2 * lag_samples + 1, dtype=np.float64)
    impulse[0] = 1.0
    impulse[lag_samples] = reflectivity
    impulse[2 * lag_samples] = reflectivity**2
    return np.convolve(source, impulse, mode="same")


def test_validate_acf_whiten_spec_rejects_bin_by_bin_and_narrow_smoothing():
    """Bin-by-bin whitening (smooth=0) and overly narrow smoothing are rejected."""
    bin_by_bin = WhitenSpec(
        taper_min_hz=0.5,
        freq_min_hz=1.0,
        freq_max_hz=8.0,
        taper_max_hz=9.0,
        smooth_half_width_hz=0.0,
    )
    with pytest.raises(ValueError, match="smooth_half_width_hz > 0"):
        validate_acf_whiten_spec(bin_by_bin)

    too_narrow = WhitenSpec(
        taper_min_hz=0.5,
        freq_min_hz=1.0,
        freq_max_hz=8.0,
        taper_max_hz=9.0,
        smooth_half_width_hz=0.2,  # full width 0.4 Hz < 3 / 2.0 s = 1.5 Hz
    )
    with pytest.raises(ValueError, match="narrower"):
        validate_acf_whiten_spec(too_narrow, target_twtt_max_s=2.0, min_bandwidth_factor=3.0)

    valid = WhitenSpec(
        taper_min_hz=0.5,
        freq_min_hz=1.0,
        freq_max_hz=8.0,
        taper_max_hz=9.0,
        smooth_half_width_hz=1.0,  # full width 2.0 Hz >= 1.5 Hz
    )
    validate_acf_whiten_spec(valid, target_twtt_max_s=2.0, min_bandwidth_factor=3.0)


@pytest.mark.parametrize("cc_type", ["cc", "pcc2"])
def test_correlate_autocorr_day_recovers_synthetic_twtt(cc_type: str):
    """Both linear CC and PCC2 autocorrelation recover a synthetic 0.80 s reflector."""
    fs_hz = 50.0
    dt_s = 1.0 / fs_hz
    twtt_true_s = 0.80
    n_samples = int(fs_hz * 600.0)  # 10 minutes of synthetic noise

    trace = _synthetic_transmission_noise(
        n_samples=n_samples,
        fs_hz=fs_hz,
        twtt_s=twtt_true_s,
        reflectivity=0.45,
        seed=123,
    )
    waveforms = trace[None, :]
    valid_mask = np.ones_like(waveforms, dtype=bool)

    whiten = WhitenSpec(
        taper_min_hz=0.5,
        freq_min_hz=1.0,
        freq_max_hz=15.0,
        taper_max_hz=18.0,
        smooth_half_width_hz=2.5,  # full width 5 Hz >> 1 / 0.8 s
    )
    lag_s, acf, n_win = correlate_autocorr_day(
        waveforms,
        valid_mask,
        sampling_rate_hz=fs_hz,
        window_samples=int(20.0 * fs_hz),
        step_samples=int(10.0 * fs_hz),
        max_lag_samples=int(3.0 * fs_hz),
        cc_type=cc_type,
        bandpass=BandpassSpec(freq_min_hz=1.0, freq_max_hz=15.0),
        whiten=whiten,
        target_twtt_max_s=1.5,
    )

    assert n_win[0] > 50
    tapered = apply_zero_lag_taper(acf[0], dt_s, mute_end_s=0.25, taper_width_s=0.15)
    assert np.all(tapered[lag_s <= 0.25] == 0.0)

    pick = pick_twtt_in_window(
        tapered,
        lag_s,
        window_s=(0.45, 1.25),
        polarity="positive",
        phase="P",
    )
    # Sub-sample pick should recover true TWTT within one sample interval.
    assert abs(pick.twtt_s - twtt_true_s) < dt_s
    assert pick.snr > 4.0


def test_subtract_array_mean_trace_removes_common_mode_artifact():
    """Clayton (2020) mean/median subtraction cancels shared artifact and preserves dipping reflector."""
    dt_s = 0.01
    lag_s = np.arange(301, dtype=np.float64) * dt_s
    true_twtts = np.array([0.85, 1.00, 1.15, 1.30, 1.45])

    common_artifact = 1.5 * np.exp(-0.5 * ((lag_s - 0.50) / 0.03) ** 2)
    mat = np.zeros((len(true_twtts), len(lag_s)), dtype=np.float64)
    for i, t2 in enumerate(true_twtts):
        mat[i] = common_artifact + 0.4 * np.exp(-0.5 * ((lag_s - t2) / 0.025) ** 2)

    cleaned = subtract_array_mean_trace(mat, method="median")
    # Common-mode artifact at 0.50 s is suppressed to near zero.
    idx_artifact = int(round(0.50 / dt_s))
    assert np.max(np.abs(cleaned[:, idx_artifact])) < 1e-6

    for i, t2 in enumerate(true_twtts):
        pick = pick_twtt_in_window(cleaned[i], lag_s, window_s=(0.70, 1.65), polarity="positive")
        assert abs(pick.twtt_s - t2) < dt_s


def test_combine_horizontal_and_bootstrap_twtt_uncertainty():
    """Horizontal stack and daily bootstrap produce accurate TWTT and positive sigma_s."""
    dt_s = 0.01
    lag_s = np.arange(301, dtype=np.float64) * dt_s
    rng = np.random.default_rng(7)

    n_days = 30
    daily_ee = np.zeros((n_days, len(lag_s)), dtype=np.float64)
    daily_nn = np.zeros((n_days, len(lag_s)), dtype=np.float64)
    for d in range(n_days):
        t_shift = 1.10 + rng.normal(0.0, 0.015)
        pulse = np.exp(-0.5 * ((lag_s - t_shift) / 0.03) ** 2)
        daily_ee[d] = pulse + rng.normal(0.0, 0.08, size=len(lag_s))
        daily_nn[d] = pulse + rng.normal(0.0, 0.08, size=len(lag_s))

    daily_hh = combine_horizontal_acf(daily_ee, daily_nn)
    pick = bootstrap_twtt_uncertainty(
        daily_hh,
        lag_s,
        window_s=(0.70, 1.50),
        polarity="positive",
        phase="S",
        n_bootstrap=100,
        seed=11,
    )
    assert pick.phase == "S"
    assert abs(pick.twtt_s - 1.10) < 0.02
    assert 0.0 < pick.sigma_s < 0.05


def test_evaluate_acf_stability_flags_monochromatic_and_diurnal_bias():
    """Stability QC distinguishes broadband stable stacks from monochromatic/diurnal artifacts."""
    dt_s = 0.02
    lag_s = np.arange(201, dtype=np.float64) * dt_s
    rng = np.random.default_rng(99)

    # Stable broadband reflector across day & night.
    pulse = np.exp(-0.5 * ((lag_s - 1.0) / 0.05) ** 2)
    stable = pulse[None, :] + rng.normal(0.0, 0.05, size=(20, len(lag_s)))
    day_mask = np.array([i % 2 == 0 for i in range(20)], dtype=bool)
    rep_stable = evaluate_acf_stability(
        stable, day_mask=day_mask, lag_s=lag_s, analysis_window_s=(0.3, 3.5)
    )
    assert rep_stable.n_days_valid == 20
    assert rep_stable.median_daily_corr > 0.8
    assert rep_stable.day_night_corr is not None and rep_stable.day_night_corr > 0.9

    # Monochromatic cultural noise during daytime only.
    diurnal = np.zeros_like(stable)
    for i in range(20):
        if day_mask[i]:
            diurnal[i] = np.cos(2.0 * np.pi * 4.0 * lag_s)
        else:
            diurnal[i] = pulse + rng.normal(0.0, 0.05, size=len(lag_s))
    rep_mono = evaluate_acf_stability(
        diurnal, day_mask=day_mask, lag_s=lag_s, analysis_window_s=(0.3, 3.5)
    )
    assert rep_mono.monochromatic_peak_ratio > rep_stable.monochromatic_peak_ratio * 3.0
    assert rep_mono.day_night_corr is not None and rep_mono.day_night_corr < 0.3
