"""Pure-array core for single-station multi-component ambient-noise autocorrelation.

Conventions
-----------
- **Lag symmetry**: an autocorrelation ``C_aa(t) = sum_tau u(tau) u(tau + t)``
  is even (``C_aa(-t) = C_aa(t)``), so only non-negative lags
  ``[0, dt, ..., max_lag_s]`` are returned.
- **Fourier & preprocessing reuse**: continuous RAM temporal normalization,
  window slicing, zero-phase bandpass, running-mean spectral whitening, and
  PCC2 phase decomposition are reused directly from :mod:`seisforge.ant.ccf.core`.
- **Spectral whitening guard**: bin-by-bin whitening
  (``smooth_half_width_hz == 0``) forces ``|S(f)|^2 = const`` and collapses the
  autocorrelation to a zero-lag delta pulse, destroying reflection phases.
  :func:`validate_acf_whiten_spec` rejects ``smooth_half_width_hz == 0`` and
  enforces a minimum smoothing width relative to ``1 / target_twtt_max_s``
  (Romero & Schimmel 2018).
- **Horizontal S-wave stack**: :func:`combine_horizontal_acf` averages ``EE``
  and ``NN`` autocorrelations ``0.5 * (EE + NN)`` to form an azimuthally
  isotropic horizontal (S-wave reflectivity) autocorrelation.
- **Units**: internal units are ``s`` and ``Hz``; no function mutates its inputs.

References
----------
- Claerbout, J. F. (1968). Synthesis of a layered medium from its acoustic
  transmission response. Geophysics, 33(2), 264-269, doi:10.1190/1.1439927.
- Romero, P., & Schimmel, M. (2018). Mapping the basement of the Ebro Basin in
  Spain with seismic ambient noise autocorrelations. J. Geophys. Res. Solid
  Earth, 123, 5052-5067, doi:10.1029/2018JB015498.
- Clayton, R. W. (2020). Imaging the subsurface with ambient noise
  autocorrelations. Seismol. Res. Lett., 91(2), 930-935, doi:10.1785/0220190272.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import signal
from scipy.fft import irfft

from seisforge.ant.ccf.core import (
    apply_bandpass,
    minimum_nfft,
    prepare_cc_spectra,
    prepare_pcc2_spectra,
    slice_windows,
    time_normalize_ram,
)
from seisforge.ant.ccf.models import CC_TYPES, WHITEN_MODES, BandpassSpec, WhitenSpec

from .models import PICK_POLARITIES, TWTTPick

__all__ = [
    "apply_zero_lag_taper",
    "bootstrap_twtt_uncertainty",
    "combine_horizontal_acf",
    "correlate_autocorr_day",
    "pick_twtt_in_window",
    "subtract_array_mean_trace",
    "validate_acf_whiten_spec",
]


def validate_acf_whiten_spec(
    whiten: WhitenSpec,
    target_twtt_max_s: float | None = None,
    *,
    min_bandwidth_factor: float = 3.0,
) -> None:
    """Validate that spectral whitening preserves autocorrelation reflection phases.

    Bin-by-bin whitening (``smooth_half_width_hz == 0``) flattens the power
    spectrum to unity and collapses the autocorrelation to a zero-lag impulse.
    When ``target_twtt_max_s`` is given, the full smoothing width
    ``2 * smooth_half_width_hz`` must be at least
    ``min_bandwidth_factor / target_twtt_max_s`` so spectral modulations with
    period ``1 / target_twtt_max_s`` are not whitened out.
    """
    if whiten.smooth_half_width_hz <= 0.0:
        raise ValueError(
            "Autocorrelation requires running-mean spectral whitening "
            "(WhitenSpec.smooth_half_width_hz > 0); bin-by-bin whitening "
            "collapses autocorrelations to a zero-lag impulse."
        )
    if target_twtt_max_s is not None:
        if not np.isfinite(target_twtt_max_s) or target_twtt_max_s <= 0.0:
            raise ValueError("target_twtt_max_s must be finite and positive.")
        if not np.isfinite(min_bandwidth_factor) or min_bandwidth_factor <= 0.0:
            raise ValueError("min_bandwidth_factor must be finite and positive.")
        full_width_hz = 2.0 * whiten.smooth_half_width_hz
        min_width_hz = min_bandwidth_factor / target_twtt_max_s
        if full_width_hz < min_width_hz:
            raise ValueError(
                f"Whitening full smoothing width ({full_width_hz:.4g} Hz) is narrower "
                f"than min_bandwidth_factor / target_twtt_max_s ({min_width_hz:.4g} Hz) "
                f"and would attenuate reflections up to {target_twtt_max_s:.4g} s."
            )


def correlate_autocorr_day(
    waveforms: np.ndarray,
    valid_mask: np.ndarray,
    *,
    sampling_rate_hz: float,
    window_samples: int,
    step_samples: int,
    max_lag_samples: int,
    lag_guard_samples: int = 0,
    cc_type: str = "pcc2",
    bandpass: BandpassSpec | None = None,
    whiten: WhitenSpec | None = None,
    whiten_mode: str = "vector_norm",
    ram_half_width_samples: int | None = None,
    taper_fraction: float = 0.05,
    target_twtt_max_s: float | None = None,
    min_whiten_bandwidth_factor: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute one day of single-channel autocorrelations (non-negative lags).

    Parameters
    ----------
    waveforms : ndarray, shape (n_channels, n_samples)
        Continuous daily traces for one component (e.g. Z, E, or N) across
        ``n_channels`` stations.
    valid_mask : ndarray of bool, shape (n_channels, n_samples)
        True where samples are valid (gap/clipped samples are False).

    Returns
    -------
    lag_s : ndarray, shape (max_lag_samples + 1,)
        Non-negative lag axis in seconds starting at 0.
    acf_mean : ndarray, shape (n_channels, max_lag_samples + 1)
        Window-averaged autocorrelation per channel (zeros where ``n_windows == 0``).
    n_windows : ndarray of int64, shape (n_channels,)
        Number of valid windows averaged per channel.
    """
    data = np.asarray(waveforms, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if data.ndim != 2 or mask.shape != data.shape:
        raise ValueError("waveforms and valid_mask must be 2-D arrays with matching shape.")
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0.0:
        raise ValueError("sampling_rate_hz must be finite and positive.")
    if max_lag_samples < 1 or lag_guard_samples < 0:
        raise ValueError("max_lag_samples must be >= 1 and lag_guard_samples >= 0.")
    if cc_type not in CC_TYPES:
        raise ValueError(f"cc_type must be one of {CC_TYPES}, got {cc_type!r}.")
    if whiten_mode not in WHITEN_MODES:
        raise ValueError(f"whiten_mode must be one of {WHITEN_MODES}, got {whiten_mode!r}.")
    if whiten is not None:
        validate_acf_whiten_spec(
            whiten,
            target_twtt_max_s=target_twtt_max_s,
            min_bandwidth_factor=min_whiten_bandwidth_factor,
        )

    n_channels = data.shape[0]
    lag_s = np.arange(max_lag_samples + 1, dtype=np.float64) / float(sampling_rate_hz)

    if ram_half_width_samples is not None:
        data, mask = time_normalize_ram(
            data,
            mask,
            half_width_samples=ram_half_width_samples,
        )

    windows, window_valid = slice_windows(
        data,
        mask,
        window_samples=window_samples,
        step_samples=step_samples,
        taper_fraction=taper_fraction,
        demean=True,
    )
    n_windows = np.sum(window_valid, axis=1, dtype=np.int64)
    if windows.shape[1] == 0:
        return lag_s, np.zeros((n_channels, max_lag_samples + 1), dtype=np.float64), n_windows

    nfft = minimum_nfft(
        window_samples,
        max_lag_samples,
        lag_guard_samples,
        circular=False,
        next_fast=True,
    )
    if cc_type == "cc":
        cc_windows = windows
        if bandpass is not None:
            cc_windows = apply_bandpass(cc_windows, sampling_rate_hz, bandpass)
            cc_windows = np.where(window_valid[:, :, None], cc_windows, 0.0)
        spectra = prepare_cc_spectra(
            cc_windows,
            window_valid,
            sampling_rate_hz,
            nfft,
            whiten=whiten,
            whiten_mode=whiten_mode,
            circular=False,
            dtype=np.complex128,
        )
    else:
        spectra = prepare_pcc2_spectra(
            windows,
            window_valid,
            sampling_rate_hz,
            nfft,
            bandpass=bandpass,
            whiten=whiten,
            whiten_mode=whiten_mode,
            circular=False,
            dtype=np.complex128,
        )

    # Sum |S(f)|^2 across windows (or across both cos/sin rows for PCC2).
    power_sum = np.sum(
        spectra.real * spectra.real + spectra.imag * spectra.imag,
        axis=1,
        dtype=np.float64,
    )
    full_acf = irfft(power_sum, n=nfft, axis=-1)
    acf_pos = np.array(full_acf[:, : max_lag_samples + 1], dtype=np.float64, copy=True)

    safe_n = np.where(n_windows > 0, n_windows, 1).astype(np.float64)
    acf_mean = np.where(n_windows[:, None] > 0, acf_pos / safe_n[:, None], 0.0)
    return lag_s, acf_mean, n_windows


def combine_horizontal_acf(acf_ee: np.ndarray, acf_nn: np.ndarray) -> np.ndarray:
    """Average E-E and N-N autocorrelations into an isotropic horizontal (S-wave) stack."""
    ee = np.asarray(acf_ee, dtype=np.float64)
    nn = np.asarray(acf_nn, dtype=np.float64)
    if ee.shape != nn.shape:
        raise ValueError(f"acf_ee shape {ee.shape} does not match acf_nn shape {nn.shape}.")
    return 0.5 * (ee + nn)


def apply_zero_lag_taper(
    acf: np.ndarray,
    dt_s: float,
    *,
    mute_end_s: float,
    taper_width_s: float,
) -> np.ndarray:
    """Mute zero-lag main lobe ``[0, mute_end_s]`` with a one-sided cosine taper.

    Applies a smooth half-cosine ramp from 0 at ``mute_end_s`` to 1 at
    ``mute_end_s + taper_width_s`` along the last axis.
    """
    arr = np.asarray(acf, dtype=np.float64)
    if arr.ndim not in (1, 2) or arr.shape[-1] == 0:
        raise ValueError("acf must be a non-empty 1-D or 2-D array.")
    if not np.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be finite and positive.")
    if not np.isfinite(mute_end_s) or mute_end_s < 0.0:
        raise ValueError("mute_end_s must be finite and non-negative.")
    if not np.isfinite(taper_width_s) or taper_width_s < 0.0:
        raise ValueError("taper_width_s must be finite and non-negative.")

    lag_s = np.arange(arr.shape[-1], dtype=np.float64) * float(dt_s)
    weights = np.ones_like(lag_s, dtype=np.float64)
    weights[lag_s <= mute_end_s] = 0.0
    if taper_width_s > 0.0:
        ramp_end = mute_end_s + taper_width_s
        in_ramp = (lag_s > mute_end_s) & (lag_s < ramp_end)
        weights[in_ramp] = 0.5 * (
            1.0 - np.cos(np.pi * (lag_s[in_ramp] - mute_end_s) / taper_width_s)
        )
    return arr * weights


def subtract_array_mean_trace(
    acf_matrix: np.ndarray,
    *,
    method: Literal["mean", "median"] = "median",
) -> np.ndarray:
    """Remove survey-wide common-mode source signature across a dense array (Clayton 2020).

    Warning: if the target reflector (e.g. basement) is completely flat across
    all stations in the array, subtracting the array mean/median will also
    attenuate that flat reflector.
    """
    mat = np.asarray(acf_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2:
        raise ValueError("acf_matrix must be 2-D with shape (n_stations >= 2, n_lags).")
    if method == "mean":
        common = np.mean(mat, axis=0, keepdims=True)
    elif method == "median":
        common = np.median(mat, axis=0, keepdims=True)
    else:
        raise ValueError(f"method must be 'mean' or 'median', got {method!r}.")
    return mat - common


def pick_twtt_in_window(
    acf: np.ndarray,
    lag_s: np.ndarray,
    *,
    window_s: tuple[float, float],
    polarity: Literal["positive", "negative", "envelope"] = "positive",
    phase: str = "P",
    noise_window_s: tuple[float, float] | None = None,
) -> TWTTPick:
    """Pick a reflection two-way travel time in ``window_s`` with sub-sample parabolic refinement."""
    trace = np.asarray(acf, dtype=np.float64)
    lags = np.asarray(lag_s, dtype=np.float64)
    if trace.ndim != 1 or lags.ndim != 1 or len(trace) != len(lags):
        raise ValueError("acf and lag_s must be 1-D arrays of equal length.")
    if polarity not in PICK_POLARITIES:
        raise ValueError(f"polarity must be one of {PICK_POLARITIES}, got {polarity!r}.")
    t0, t1 = float(window_s[0]), float(window_s[1])
    if not (np.isfinite(t0) and np.isfinite(t1) and 0.0 < t0 < t1):
        raise ValueError("window_s must be a positive increasing (t_min, t_max) pair.")

    in_win = (lags >= t0) & (lags <= t1)
    win_indices = np.flatnonzero(in_win)
    if len(win_indices) < 3:
        raise ValueError("Picking window contains fewer than 3 samples.")

    if polarity == "positive":
        objective = trace
    elif polarity == "negative":
        objective = -trace
    else:
        objective = np.abs(signal.hilbert(trace))

    local_idx = int(np.argmax(objective[win_indices]))
    peak_idx = int(win_indices[local_idx])

    # Parabolic sub-sample refinement when peak is strictly interior to the window.
    twtt_s = float(lags[peak_idx])
    dt_s = float(lags[1] - lags[0])
    if 0 < local_idx < len(win_indices) - 1:
        y_m = float(objective[peak_idx - 1])
        y_0 = float(objective[peak_idx])
        y_p = float(objective[peak_idx + 1])
        denom = y_m - 2.0 * y_0 + y_p
        if denom < 0.0:
            delta = 0.5 * (y_m - y_p) / denom
            delta = float(np.clip(delta, -0.5, 0.5))
            twtt_s = float(lags[peak_idx] + delta * dt_s)

    peak_amp = float(trace[peak_idx])
    if noise_window_s is not None:
        nt0, nt1 = float(noise_window_s[0]), float(noise_window_s[1])
        noise_mask = (lags >= nt0) & (lags <= nt1)
    else:
        noise_mask = (lags > t1) & np.isfinite(trace)
    if np.any(noise_mask):
        rms_noise = float(np.sqrt(np.mean(trace[noise_mask] ** 2)))
    else:
        rms_noise = float(np.sqrt(np.mean(trace[in_win] ** 2)))
    snr = float(abs(peak_amp) / rms_noise) if rms_noise > 0.0 else np.inf

    return TWTTPick(
        phase=phase,
        twtt_s=twtt_s,
        sigma_s=dt_s,
        amplitude=peak_amp,
        polarity=polarity,
        snr=snr,
        window_s=(t0, t1),
    )


def bootstrap_twtt_uncertainty(
    daily_acfs: np.ndarray,
    lag_s: np.ndarray,
    *,
    window_s: tuple[float, float],
    polarity: Literal["positive", "negative", "envelope"] = "positive",
    phase: str = "P",
    n_bootstrap: int = 200,
    seed: int = 0,
    noise_window_s: tuple[float, float] | None = None,
) -> TWTTPick:
    """Estimate TWTT pick and empirical standard error by bootstrapping daily ACFs."""
    daily = np.asarray(daily_acfs, dtype=np.float64)
    lags = np.asarray(lag_s, dtype=np.float64)
    if daily.ndim != 2 or daily.shape[1] != len(lags):
        raise ValueError("daily_acfs must have shape (n_days, len(lag_s)).")
    valid_days = np.any(daily != 0.0, axis=1) & np.all(np.isfinite(daily), axis=1)
    daily_valid = daily[valid_days]
    n_days = daily_valid.shape[0]
    if n_days < 2:
        raise ValueError("At least 2 valid daily ACFs are required for bootstrap uncertainty.")
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be at least 10.")

    full_stack = np.mean(daily_valid, axis=0)
    base_pick = pick_twtt_in_window(
        full_stack,
        lags,
        window_s=window_s,
        polarity=polarity,
        phase=phase,
        noise_window_s=noise_window_s,
    )

    rng = np.random.default_rng(seed)
    boot_twtts = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n_days, size=n_days)
        stack_i = np.mean(daily_valid[idx], axis=0)
        boot_twtts[i] = pick_twtt_in_window(
            stack_i,
            lags,
            window_s=window_s,
            polarity=polarity,
            phase=phase,
            noise_window_s=noise_window_s,
        ).twtt_s

    dt_s = float(lags[1] - lags[0])
    # Floor empirical sigma at half a sample interval so zero-variance synthetic
    # stacks remain usable as Gaussian standard deviations.
    sigma_s = float(max(np.std(boot_twtts, ddof=1), 0.5 * dt_s))
    return TWTTPick(
        phase=base_pick.phase,
        twtt_s=base_pick.twtt_s,
        sigma_s=sigma_s,
        amplitude=base_pick.amplitude,
        polarity=base_pick.polarity,
        snr=base_pick.snr,
        window_s=base_pick.window_s,
    )
