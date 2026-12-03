"""Independent numerical checks for 1D plane-wave reflectivity autocorrelation synthesis."""

from __future__ import annotations

import numpy as np
import pytest

from seisforge.ant.acf import (
    layered_reflectivity_spectrum,
    pick_twtt_in_window,
    synthetic_reflectivity_acf,
)
from seisforge.ant.ccf.models import BandpassSpec
from seisforge.inv import (
    ConstantVs,
    DiscretizationConfig,
    Interface,
    LayeredModel,
    ParameterizedVsModel,
    VsSegment,
)


def _independent_transmission_power_2x2(
    model: LayeredModel,
    freqs_hz: np.ndarray,
    *,
    phase: str = "S",
    slowness_s_per_km: float = 0.0,
) -> np.ndarray:
    """Independent 2x2 displacement-traction propagator for surface transmission |T(f)|^2.

    Propagates state vector [u, sigma / (-i omega)] from z = 0 (free surface: u=1,
    traction=0) down to top of the half-space to obtain the upward incident wave
    amplitude in the half-space, then applies Claerbout's energy flux scaling
    (Z_0 / (4 Z_N)) * |T_surf|^2.
    """
    v = model.vp if phase == "P" else model.vs
    q = np.sqrt(1.0 / (v * v) - slowness_s_per_km**2)
    z_imp = model.rho * (v * v) * q if phase == "S" else model.rho / q
    omega = 2.0 * np.pi * freqs_hz

    # Start at free surface: u(0) = 1, reduced traction tau(0) = 0.
    u = np.ones_like(omega, dtype=np.complex128)
    tau = np.zeros_like(omega, dtype=np.complex128)

    for j in range(len(model.thickness) - 1):
        phi = omega * model.thickness[j] * q[j]
        c = np.cos(phi)
        s = np.sin(phi)
        u_next = c * u + (1j * s / z_imp[j]) * tau
        tau_next = (1j * z_imp[j] * s) * u + c * tau
        u, tau = u_next, tau_next

    # In the half-space, u = A_down + B_up, tau = Z_N * (A_down - B_up)
    # => B_up = 0.5 * (u - tau / Z_N). Surface transmission T_surf = u(0) / B_up = 1 / B_up.
    b_up = 0.5 * (u - tau / z_imp[-1])
    t_surf = 1.0 / b_up
    return np.real((z_imp[0] / (4.0 * z_imp[-1])) * (np.abs(t_surf) ** 2))


def test_claerbout_identity_matches_independent_2x2_propagator():
    """Bottom-up reflection recursion matches independent 2x2 propagator transmission power."""
    model = LayeredModel(
        thickness=np.array([0.3, 0.5, 1.1, 0.0]),
        vp=np.array([1.6, 2.4, 4.2, 6.0]),
        vs=np.array([0.6, 1.1, 2.3, 3.5]),
        rho=np.array([1.9, 2.2, 2.5, 2.8]),
    )
    freqs = np.linspace(0.1, 6.0, 120)

    for phase, p in (("P", 0.0), ("S", 0.0), ("S", 0.15), ("P", 0.10)):
        _, p_acf = layered_reflectivity_spectrum(model, freqs, phase=phase, slowness_s_per_km=p)
        p_prop = _independent_transmission_power_2x2(model, freqs, phase=phase, slowness_s_per_km=p)
        # Lossless Claerbout energy-conservation identity is algebraically exact.
        np.testing.assert_allclose(p_acf, p_prop, rtol=1e-10, atol=1e-12)


def test_halfspace_limit_has_no_reflections():
    """A homogeneous stack produces P_acf(f) == 1 and exact delta(t) with zero reflections."""
    homog = LayeredModel(
        thickness=np.array([0.5, 0.5, 0.0]),
        vp=np.array([3.0, 3.0, 3.0]),
        vs=np.array([1.7, 1.7, 1.7]),
        rho=np.array([2.4, 2.4, 2.4]),
    )
    res = synthetic_reflectivity_acf(
        homog,
        dt_s=0.01,
        max_lag_s=3.0,
        phase="P",
        normalize_zero_lag=True,
    )
    np.testing.assert_allclose(res.power_spectrum, 1.0, rtol=1e-12)
    assert res.acf[0] == pytest.approx(1.0, abs=1e-12)
    assert np.max(np.abs(res.acf[1:])) < 1e-12


def test_two_layer_primary_polarity_and_multiple_decay():
    """Hard basement beneath soft sediment produces negative primary at t2 and positive multiple at 2*t2."""
    h_sed = 0.6
    vp_sed, vp_base = 2.0, 5.0
    rho_sed, rho_base = 2.0, 2.7
    t2_exact = 2.0 * h_sed / vp_sed  # 0.60 s
    z1, z2 = rho_sed * vp_sed, rho_base * vp_base
    r_imp = (z2 - z1) / (z2 + z1)

    model = LayeredModel(
        thickness=np.array([h_sed, 0.0]),
        vp=np.array([vp_sed, vp_base]),
        vs=np.array([0.8, 3.0]),
        rho=np.array([rho_sed, rho_base]),
    )
    res = synthetic_reflectivity_acf(
        model,
        dt_s=0.005,
        max_lag_s=2.0,
        phase="P",
        include_free_surface_multiples=True,
        normalize_zero_lag=True,
    )

    idx_1 = int(round(t2_exact / res.dt_s))
    idx_2 = int(round(2.0 * t2_exact / res.dt_s))
    # Primary is negative (-r_imp), first free-surface multiple is positive (+r_imp^2).
    assert res.acf[idx_1] == pytest.approx(-r_imp, rel=1e-3)
    assert res.acf[idx_2] == pytest.approx(+r_imp**2, rel=1e-3)


def test_slowness_window_shifts_primary_earlier_and_gradational_interface_attenuates_hf():
    """Oblique slowness window shifts apparent TWTT earlier; gradational interface weakens HF reflection."""
    sharp_model = ParameterizedVsModel(
        segments=(
            VsSegment(name="sediment", top=0.0, bottom=0.8, profile=ConstantVs(0.8)),
            VsSegment(name="basement", top=0.8, bottom=6.0, profile=ConstantVs(3.2)),
        ),
        interfaces=(Interface(name="basement_top", depth_km=0.8, width_km=0.0),),
    )
    grad_model = ParameterizedVsModel(
        segments=(
            VsSegment(name="sediment", top=0.0, bottom=0.8, profile=ConstantVs(0.8)),
            VsSegment(name="basement", top=0.8, bottom=6.0, profile=ConstantVs(3.2)),
        ),
        interfaces=(Interface(name="basement_top", depth_km=0.8, width_km=0.35),),
    )
    sharp_layered = sharp_model.to_layered_model(DiscretizationConfig(dz=0.02, zmax=6.0))
    grad_layered = grad_model.to_layered_model(DiscretizationConfig(dz=0.02, zmax=6.0))

    bp = BandpassSpec(freq_min_hz=2.0, freq_max_hz=12.0)
    res_vert = synthetic_reflectivity_acf(
        sharp_layered,
        dt_s=0.005,
        max_lag_s=2.0,
        phase="P",
        slowness_range_s_per_km=(0.0, 0.0),
        bandpass=bp,
        zero_lag_mute_s=0.2,
        zero_lag_taper_s=0.1,
    )
    res_oblique = synthetic_reflectivity_acf(
        sharp_layered,
        dt_s=0.005,
        max_lag_s=2.0,
        phase="P",
        # Sub-critical for basement Vp ~ 5.40 km/s (1/Vp ~ 0.185 s/km).
        slowness_range_s_per_km=(0.0, 0.17),
        bandpass=bp,
        zero_lag_mute_s=0.2,
        zero_lag_taper_s=0.1,
    )
    res_grad = synthetic_reflectivity_acf(
        grad_layered,
        dt_s=0.005,
        max_lag_s=2.0,
        phase="P",
        slowness_range_s_per_km=(0.0, 0.0),
        bandpass=bp,
        zero_lag_mute_s=0.2,
        zero_lag_taper_s=0.1,
    )

    # Hard basement -> negative primary peak.
    pick_vert = pick_twtt_in_window(res_vert.acf, res_vert.lag_s, window_s=(0.4, 1.2), polarity="negative")
    pick_oblique = pick_twtt_in_window(
        res_oblique.acf, res_oblique.lag_s, window_s=(0.4, 1.2), polarity="negative"
    )
    pick_grad = pick_twtt_in_window(res_grad.acf, res_grad.lag_s, window_s=(0.4, 1.2), polarity="negative")

    assert pick_oblique.twtt_s < pick_vert.twtt_s
    assert abs(pick_grad.amplitude) < 0.5 * abs(pick_vert.amplitude)
