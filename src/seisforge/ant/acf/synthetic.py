"""1D plane-wave reflectivity forward model for single-station autocorrelations.

Computes synthetic zero-offset (or slowness-windowed) body-wave autocorrelation
waveforms for a 1D layered medium via stable bottom-up reflection recursion
(Kennett 1983) and Claerbout's (1968) transmission-reflectivity identity.

Physical conventions
--------------------
- **Fourier / time convention**: ``exp(-i omega t)`` matching ``scipy.fft.rfft``
  and :mod:`seisforge.ant.ccf.core`. A wave propagating downward across layer
  ``j`` of thickness ``h_j`` with vertical slowness ``q_j = sqrt(1/v_j^2 - p^2)``
  acquires phase ``exp(+i omega h_j q_j)``; round-trip phase is
  ``exp(+2 i omega h_j q_j)``.
- **Sign & polarity convention (displacement / velocity autocorrelation)**:
  At the free surface (``z = 0``, zero traction), the displacement reflection
  coefficient is ``R_FS = +1``. At an internal boundary from layer ``j`` above
  to ``j + 1`` below with effective impedances ``Z_j`` and ``Z_{j+1}``, the
  downward displacement reflection coefficient is
  ``r_D = (Z_j - Z_{j+1}) / (Z_j + Z_{j+1}) = -R_imp``.
  Consequently, a downward impedance increase (e.g. soft sediment over stiff
  basement, ``Z_{j+1} > Z_j``) produces a **negative** primary reflection peak
  at ``t = t_2`` (amplitude ``-R_imp``), followed by a **positive** first
  free-surface multiple at ``t = 2 t_2`` (amplitude ``+R_imp^2``).
- **Claerbout identity**: for a lossless layered stack over a half-space, the
  normalized autocorrelation power spectrum of the surface transmission
  response is

      P_acf(omega) = (1 - |R_D^(0)(omega)|^2) / |1 - R_D^(0)(omega)|^2
                   = 1 + 2 Re[R_D^(0)(omega) / (1 - R_D^(0)(omega))]

  which contains the zero-lag impulse (``1``), all primary reflections, all
  internal multiples, and all free-surface multiples.
- **Slowness dependence**:
  - ``phase="S"`` uses exact elastic SH effective impedance
    ``Z_j(p) = rho_j * vs_j^2 * sqrt(1/vs_j^2 - p^2)``.
  - ``phase="P"`` uses acoustic P effective impedance
    ``Z_j(p) = rho_j / sqrt(1/vp_j^2 - p^2)`` (exact at ``p = 0``; neglects
    P-SV mode conversions for ``p > 0``).
- **Time-domain aliasing control**: ``nfft`` is chosen so ``T_fft = nfft * dt``
  exceeds ``max(max_lag_s * 4, min_fft_duration_s)``; optional complex
  frequency shift ``omega -> omega + i * damping_rad_s`` or finite ``Q``
  further suppresses wrap-around of late reverberations.
- **Units**: km, km/s, g/cm^3, s, Hz, s/km. Inputs are never mutated.

References
----------
- Claerbout, J. F. (1968). Synthesis of a layered medium from its acoustic
  transmission response. Geophysics, 33(2), 264-269, doi:10.1190/1.1439927.
- Kennett, B. L. N. (1983). Seismic Wave Propagation in Stratified Media.
  Cambridge University Press.
- Phạm, T.-S., & Tkalčić, H. (2017). On the feasibility and use of teleseismic
  P wave coda autocorrelation for mapping shallow seismic discontinuities.
  J. Geophys. Res. Solid Earth, 122(5), 3776-3791, doi:10.1002/2017JB013975.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfftfreq

from seisforge.ant.ccf.core import apply_bandpass, spectral_whiten_windows
from seisforge.ant.ccf.models import BandpassSpec, WhitenSpec
from seisforge.inv.model import LayeredModel

from .core import apply_zero_lag_taper, validate_acf_whiten_spec

__all__ = [
    "ReflectivityACFResult",
    "layered_reflectivity_spectrum",
    "synthetic_reflectivity_acf",
]


@dataclass(frozen=True)
class ReflectivityACFResult:
    """Synthetic 1D plane-wave reflectivity autocorrelation waveform and spectrum."""

    phase: str
    lag_s: np.ndarray
    acf: np.ndarray
    frequencies_hz: np.ndarray
    power_spectrum: np.ndarray
    dt_s: float
    slowness_range_s_per_km: tuple[float, float]


def _effective_impedance_and_tau(
    thickness_km: np.ndarray,
    velocity_km_s: np.ndarray,
    rho_g_cm3: np.ndarray,
    *,
    phase: str,
    slowness_s_per_km: float,
    q_factor: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return complex effective impedance Z_j and one-way vertical travel time tau_j."""
    v = velocity_km_s.astype(np.complex128)
    if q_factor is not None:
        # Constant-Q causal attenuation in exp(-i omega t) convention:
        # v_eff = v * (1 - i / (2 Q)) gives Im(1/v_eff) > 0 -> exp(+i omega h / v_eff) decays.
        v = v * (1.0 - 1j / (2.0 * float(q_factor)))

    p = float(slowness_s_per_km)
    q_sq = 1.0 / (v * v) - p * p
    if q_factor is None and np.any(np.real(q_sq) <= 0.0):
        raise ValueError(
            f"Slowness {p:g} s/km is critical or post-critical for {phase} wave in this model."
        )
    q = np.sqrt(q_sq)
    # Choose physical branch with Re(q) >= 0 and Im(q) >= 0 so exp(+i omega h q) decays.
    q = np.where(np.imag(q) < 0.0, -q, q)

    if phase == "S":
        # Exact elastic SH impedance: mu * q = rho * v^2 * q
        impedance = rho_g_cm3 * (v * v) * q
    else:
        # Acoustic P impedance: rho / q (equals rho * v at p = 0)
        impedance = rho_g_cm3 / q

    tau_s = thickness_km[:-1] * q[:-1]
    return impedance, tau_s


def layered_reflectivity_spectrum(
    model: LayeredModel,
    frequencies_hz: np.ndarray,
    *,
    phase: str = "P",
    slowness_s_per_km: float = 0.0,
    q_factor: float | None = None,
    include_free_surface_multiples: bool = True,
    damping_rad_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute downward reflectivity ``R_D^(0)(f)`` and Claerbout power spectrum ``P_acf(f)``.

    Parameters
    ----------
    model : LayeredModel
        Layered elastic model (last layer is half-space with thickness 0).
    frequencies_hz : ndarray, shape (n_freqs,)
        Non-negative frequencies in Hz.
    phase : {"P", "S"}, optional
        Body-wave phase (``"P"`` uses ``model.vp``, ``"S"`` uses ``model.vs``).
    slowness_s_per_km : float, optional
        Horizontal slowness ``p >= 0`` in s/km (default: 0.0, vertical incidence).
    q_factor : float, optional
        Optional uniform quality factor ``Q > 0`` for anelastic attenuation.
    include_free_surface_multiples : bool, optional
        If True (default), include all free-surface multiples via
        ``R_free = R_D^(0) / (1 - R_D^(0))``; if False, return only
        ``1 + 2 Re[R_D^(0)]`` (internal multiples only, no free-surface bounces).
    damping_rad_s : float, optional
        Optional imaginary frequency shift ``omega -> omega + i * damping_rad_s``
        (``>= 0``) to suppress time-domain wrap-around.

    Returns
    -------
    r_top : ndarray of complex128, shape (n_freqs,)
        Total downward displacement reflectivity ``R_D^(0)(omega)`` at ``z = 0+``.
    power_spectrum : ndarray of float64, shape (n_freqs,)
        Claerbout autocorrelation power spectrum ``1 + 2 Re[R_eff(omega)]``.
    """
    phase_u = str(phase).upper()
    if phase_u not in {"P", "S"}:
        raise ValueError(f"phase must be 'P' or 'S', got {phase!r}.")
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    if freqs.ndim != 1 or len(freqs) == 0 or np.any(~np.isfinite(freqs)) or np.any(freqs < 0.0):
        raise ValueError("frequencies_hz must be a non-empty 1-D array of non-negative finite values.")
    if not np.isfinite(slowness_s_per_km) or slowness_s_per_km < 0.0:
        raise ValueError("slowness_s_per_km must be finite and non-negative.")
    if q_factor is not None and (not np.isfinite(q_factor) or q_factor <= 0.0):
        raise ValueError("q_factor must be finite and positive when provided.")
    if not np.isfinite(damping_rad_s) or damping_rad_s < 0.0:
        raise ValueError("damping_rad_s must be finite and non-negative.")

    velocities = model.vp if phase_u == "P" else model.vs
    impedance, tau_s = _effective_impedance_and_tau(
        model.thickness,
        velocities,
        model.rho,
        phase=phase_u,
        slowness_s_per_km=slowness_s_per_km,
        q_factor=q_factor,
    )

    omega = 2.0 * np.pi * freqs + 1j * float(damping_rad_s)
    n_finite = len(model.thickness) - 1
    r_down = np.zeros(len(freqs), dtype=np.complex128)

    # Bottom-up Kennett recursion from top of half-space to z = 0+.
    for j in range(n_finite - 1, -1, -1):
        z_above = impedance[j]
        z_below = impedance[j + 1]
        r_local = (z_above - z_below) / (z_above + z_below)
        r_bot = (r_local + r_down) / (1.0 + r_local * r_down)
        phase_shift = np.exp(2j * omega * tau_s[j])
        r_down = r_bot * phase_shift

    if include_free_surface_multiples:
        r_eff = r_down / (1.0 - r_down)
    else:
        r_eff = r_down

    power_spectrum = np.real(1.0 + 2.0 * r_eff)
    return r_down, power_spectrum


def synthetic_reflectivity_acf(
    model: LayeredModel,
    *,
    dt_s: float,
    max_lag_s: float,
    phase: str = "P",
    slowness_range_s_per_km: tuple[float, float] = (0.0, 0.0),
    n_slowness: int = 16,
    q_factor: float | None = None,
    include_free_surface_multiples: bool = True,
    bandpass: BandpassSpec | None = None,
    whiten: WhitenSpec | None = None,
    whiten_mode: str = "vector_norm",
    zero_lag_mute_s: float | None = None,
    zero_lag_taper_s: float = 0.0,
    normalize_zero_lag: bool = True,
    min_fft_duration_s: float = 40.0,
    damping_rad_s: float = 0.0,
) -> ReflectivityACFResult:
    """Synthesize a 1D plane-wave reflectivity autocorrelation waveform.

    Applies the same frequency-domain bandpass, optional running-mean spectral
    whitening, and optional zero-lag cosine mute used on real data in
    :mod:`seisforge.ant.acf.core`.

    Parameters
    ----------
    model : LayeredModel
        Layered elastic model (units: km, km/s, g/cm^3).
    dt_s : float
        Output sample interval in seconds.
    max_lag_s : float
        Maximum non-negative lag returned in seconds.
    phase : {"P", "S"}, optional
        Body-wave phase (``"P"`` for ZZ-like, ``"S"`` for HH-like).
    slowness_range_s_per_km : tuple of (float, float), optional
        ``(p_min, p_max)`` horizontal slowness integration window in s/km.
        When ``p_min == p_max`` (default ``(0.0, 0.0)``), evaluates a single
        ray parameter (vertical incidence for 0.0). When ``p_max > p_min``,
        integrates over ``p`` with ``n_slowness``-point Gauss-Legendre
        quadrature weighted by ``p`` (2D horizontal slowness annulus
        ``p dp``; uniform in ``p`` if ``p_min == 0`` uses ``2 p / p_max^2``).
    n_slowness : int, optional
        Number of Gauss-Legendre quadrature points when ``p_max > p_min``
        (assumed default: 16).
    q_factor : float, optional
        Optional uniform quality factor ``Q > 0``.
    include_free_surface_multiples : bool, optional
        Include free-surface multiples (default: True).
    bandpass : BandpassSpec, optional
        Optional zero-phase Butterworth bandpass applied symmetrically in time.
    whiten : WhitenSpec, optional
        Optional running-mean spectral whitening applied to the raw reflection
        spectrum before ``irfft`` (uses :func:`validate_acf_whiten_spec`).
    whiten_mode : {"vector_norm", "classic"}, optional
        Whitening denominator mode (shared with ``ant.ccf``).
    zero_lag_mute_s : float, optional
        If provided, mute lags ``[0, zero_lag_mute_s]`` after normalization.
    zero_lag_taper_s : float, optional
        One-sided cosine ramp width in seconds after ``zero_lag_mute_s``.
    normalize_zero_lag : bool, optional
        If True (default), divide the time-domain ACF by its zero-lag value
        ``acf[0]`` before any zero-lag muting so reflection amplitudes are
        directly readable as fractions of the zero-lag peak.
    min_fft_duration_s : float, optional
        Minimum FFT duration in seconds to prevent reverberation wrap-around
        (assumed default: 40.0).
    damping_rad_s : float, optional
        Optional imaginary frequency damping ``>= 0`` in rad/s.
    """
    if not np.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be finite and positive.")
    if not np.isfinite(max_lag_s) or max_lag_s <= 0.0:
        raise ValueError("max_lag_s must be finite and positive.")
    p_min, p_max = float(slowness_range_s_per_km[0]), float(slowness_range_s_per_km[1])
    if not (np.isfinite(p_min) and np.isfinite(p_max) and 0.0 <= p_min <= p_max):
        raise ValueError("slowness_range_s_per_km must satisfy 0 <= p_min <= p_max.")
    if n_slowness < 1:
        raise ValueError("n_slowness must be at least 1.")
    if whiten is not None:
        validate_acf_whiten_spec(whiten)

    fs_hz = 1.0 / float(dt_s)
    max_lag_samples = int(round(max_lag_s / dt_s))
    min_duration = max(float(min_fft_duration_s), 4.0 * max_lag_s)
    nfft = next_fast_len(max(int(np.ceil(min_duration * fs_hz)), 2 * max_lag_samples + 2))
    if nfft % 2 == 1:
        nfft += 1

    freqs_hz = rfftfreq(nfft, d=dt_s)

    if p_min == p_max:
        _, power_spec = layered_reflectivity_spectrum(
            model,
            freqs_hz,
            phase=phase,
            slowness_s_per_km=p_min,
            q_factor=q_factor,
            include_free_surface_multiples=include_free_surface_multiples,
            damping_rad_s=damping_rad_s,
        )
    else:
        nodes, weights = np.polynomial.legendre.leggauss(n_slowness)
        p_grid = 0.5 * (p_max - p_min) * nodes + 0.5 * (p_max + p_min)
        # Weight by 2D horizontal slowness annulus area element p dp.
        w_annulus = weights * p_grid
        w_annulus = w_annulus / np.sum(w_annulus)
        power_spec = np.zeros(len(freqs_hz), dtype=np.float64)
        for p_val, w_val in zip(p_grid, w_annulus):
            _, p_spec = layered_reflectivity_spectrum(
                model,
                freqs_hz,
                phase=phase,
                slowness_s_per_km=float(p_val),
                q_factor=q_factor,
                include_free_surface_multiples=include_free_surface_multiples,
                damping_rad_s=damping_rad_s,
            )
            power_spec += float(w_val) * p_spec

    # Transform to full circular time series (zero lag at index 0), shift to
    # centered two-sided trace so zero-phase bandpass/whitening preserve exact
    # even symmetry around t = 0.
    raw_circular = irfft(power_spec, n=nfft)
    centered = np.fft.fftshift(raw_circular)
    if damping_rad_s > 0.0:
        center_idx = nfft // 2
        lags_two_sided = np.abs(np.arange(nfft, dtype=np.float64) - center_idx) * dt_s
        centered = centered * np.exp(damping_rad_s * lags_two_sided)

    if bandpass is not None:
        centered = apply_bandpass(centered[None, :], fs_hz, bandpass)[0]

    if whiten is not None:
        centered = spectral_whiten_windows(
            centered[None, None, :],
            np.array([[True]]),
            fs_hz,
            whiten,
            mode=whiten_mode,
        )[0, 0]

    center_idx = nfft // 2
    acf_pos = np.array(
        centered[center_idx : center_idx + max_lag_samples + 1],
        dtype=np.float64,
        copy=True,
    )
    if normalize_zero_lag and abs(acf_pos[0]) > 0.0:
        acf_pos = acf_pos / abs(acf_pos[0])

    if zero_lag_mute_s is not None:
        acf_pos = apply_zero_lag_taper(
            acf_pos,
            dt_s,
            mute_end_s=zero_lag_mute_s,
            taper_width_s=zero_lag_taper_s,
        )

    lag_s = np.arange(max_lag_samples + 1, dtype=np.float64) * float(dt_s)
    return ReflectivityACFResult(
        phase=str(phase).upper(),
        lag_s=lag_s,
        acf=acf_pos,
        frequencies_hz=freqs_hz,
        power_spectrum=power_spec,
        dt_s=float(dt_s),
        slowness_range_s_per_km=(p_min, p_max),
    )
