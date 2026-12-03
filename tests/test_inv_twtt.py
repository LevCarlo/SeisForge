"""Independent numerical checks for interface TWTT forward modeling, constraints, and joint MCMC."""

from __future__ import annotations

import numpy as np
import pytest

from seisforge.inv import (
    ConstantVs,
    ConstraintSuite,
    DiscretizationConfig,
    DispersionObservation,
    DispersionRequest,
    ForwardError,
    GeophysicalPrior,
    GradientVs,
    Interface,
    InterfaceReflectivityConstraint,
    InterfaceTWTTObservation,
    InterfaceTWTTRequest,
    JointInversionTarget,
    LayeredModel,
    MetropolisConfig,
    ModelParameterization,
    ParameterizedVsModel,
    ParameterSpec,
    PositiveVelocityConstraint,
    ScalingConfig,
    UniformPrior,
    VsSegment,
    constraints_from_config,
    evaluate_joint_likelihood,
    extract_prediction_ensemble,
    predict_dispersion,
    predict_interface_twtt,
    run_metropolis_chain,
)


def _two_layer_model(
    *,
    h_sed_km: float = 0.6,
    vs_sed_km_s: float = 0.8,
    vp_sed_km_s: float = 2.0,
    rho_sed_g_cm3: float = 2.1,
    vs_base_km_s: float = 3.2,
    vp_base_km_s: float = 5.6,
    rho_base_g_cm3: float = 2.7,
) -> LayeredModel:
    return LayeredModel(
        thickness=np.array([h_sed_km, 0.0]),
        vp=np.array([vp_sed_km_s, vp_base_km_s]),
        vs=np.array([vs_sed_km_s, vs_base_km_s]),
        rho=np.array([rho_sed_g_cm3, rho_base_g_cm3]),
        segment_index=np.array([0, 1], dtype=int),
    )


def test_predict_interface_twtt_analytic_two_layer():
    """Exact match against 2*H/V and normal-incidence acoustic/shear impedance contrast."""
    model = _two_layer_model()
    pred = predict_interface_twtt(model, InterfaceTWTTRequest(interface_index=0, phases=("P", "S")))

    expected_tp = 2.0 * 0.6 / 2.0
    expected_ts = 2.0 * 0.6 / 0.8
    expected_rp = (2.7 * 5.6 - 2.1 * 2.0) / (2.7 * 5.6 + 2.1 * 2.0)
    expected_rs = (2.7 * 3.2 - 2.1 * 0.8) / (2.7 * 3.2 + 2.1 * 0.8)

    assert pred.phases == ("P", "S")
    assert pred.interface_depth_km == pytest.approx(0.6, rel=1e-12)
    # Analytic formula on a two-layer stack is exact up to floating-point roundoff.
    np.testing.assert_allclose(pred.twtt_s, [expected_tp, expected_ts], rtol=1e-12)
    np.testing.assert_allclose(pred.reflectivity, [expected_rp, expected_rs], rtol=1e-12)


def test_predict_interface_twtt_gradient_layer_converges_to_exact_integral():
    """Discretized gradient overburden converges to 2/g * ln(1 + g*H/v0)."""
    h_sed_km = 1.2
    v0 = 0.5
    v1 = 1.7
    g = (v1 - v0) / h_sed_km
    exact_twtt_s = (2.0 / g) * np.log(1.0 + g * h_sed_km / v0)

    errors = []
    for dz_km in (0.2, 0.05, 0.01):
        model = ParameterizedVsModel(
            segments=(
                VsSegment(
                    name="sediment",
                    top=0.0,
                    bottom=h_sed_km,
                    profile=GradientVs(top=v0, bottom=v1),
                    scaling=ScalingConfig(),
                ),
                VsSegment(
                    name="basement",
                    top=h_sed_km,
                    bottom=5.0,
                    profile=ConstantVs(3.2),
                    scaling=ScalingConfig(),
                ),
            ),
            interfaces=(Interface(name="basement_top", depth_km=h_sed_km),),
        )
        layered = model.to_layered_model(DiscretizationConfig(dz=dz_km, zmax=5.0))
        pred = predict_interface_twtt(layered, InterfaceTWTTRequest(interface_index=0, phases=("S",)))
        errors.append(abs(float(pred.twtt_s[0]) - exact_twtt_s))

    # Midpoint-rule integration on a smooth gradient converges at O(dz^2).
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 1e-4


def test_predict_interface_twtt_non_vertical_incidence_and_post_critical():
    """Non-zero slowness reduces TWTT per Snell's law; post-critical p raises ForwardError."""
    model = _two_layer_model(h_sed_km=0.8, vp_sed_km_s=2.0, vs_sed_km_s=0.8)
    p = 0.25  # s/km, sub-critical for both Vp=2.0 (1/Vp=0.5) and Vs=0.8 (1/Vs=1.25)

    pred_vert = predict_interface_twtt(model, InterfaceTWTTRequest(phases=("P", "S"), slowness_s_per_km=0.0))
    pred_oblique = predict_interface_twtt(model, InterfaceTWTTRequest(phases=("P", "S"), slowness_s_per_km=p))

    expected_tp = 2.0 * 0.8 * np.sqrt(1.0 / 2.0**2 - p**2)
    expected_ts = 2.0 * 0.8 * np.sqrt(1.0 / 0.8**2 - p**2)
    np.testing.assert_allclose(pred_oblique.twtt_s, [expected_tp, expected_ts], rtol=1e-12)
    assert np.all(pred_oblique.twtt_s < pred_vert.twtt_s)

    # p = 0.6 > 1/Vp = 0.5 is post-critical for P wave -> ForwardError.
    with pytest.raises(ForwardError, match="post-critical"):
        predict_interface_twtt(model, InterfaceTWTTRequest(phases=("P",), slowness_s_per_km=0.6))


def test_predict_interface_twtt_failure_policies():
    """Missing segment_index or invalid interface_index raises ForwardError."""
    no_seg = LayeredModel(
        thickness=np.array([0.5, 0.0]),
        vp=np.array([2.0, 5.5]),
        vs=np.array([0.8, 3.2]),
        rho=np.array([2.1, 2.7]),
    )
    with pytest.raises(ForwardError, match="segment_index"):
        predict_interface_twtt(no_seg, InterfaceTWTTRequest(interface_index=0, phases=("P",)))

    two_layer = _two_layer_model()
    with pytest.raises(ForwardError, match="not present"):
        predict_interface_twtt(two_layer, InterfaceTWTTRequest(interface_index=1, phases=("P",)))


def test_interface_reflectivity_constraint_and_config():
    """InterfaceReflectivityConstraint enforces impedance contrast sign and magnitude."""
    model_pos = _two_layer_model(vs_sed_km_s=0.8, vs_base_km_s=3.2)
    model_neg = _two_layer_model(
        vs_sed_km_s=3.2, vp_sed_km_s=5.6, rho_sed_g_cm3=2.7,
        vs_base_km_s=0.8, vp_base_km_s=2.0, rho_base_g_cm3=2.1,
    )
    dummy_param_model = ParameterizedVsModel(
        segments=(
            VsSegment(name="sed", top=0.0, bottom=0.6, profile=ConstantVs(0.8)),
            VsSegment(name="base", top=0.6, bottom=5.0, profile=ConstantVs(3.2)),
        ),
        interfaces=(Interface(name="base_top", depth_km=0.6),),
    )

    c_pos = InterfaceReflectivityConstraint(interface_index=0, phase="S", sign=1, min_abs_reflectivity=0.2)
    c_neg = InterfaceReflectivityConstraint(interface_index=0, phase="S", sign=-1, min_abs_reflectivity=0.2)
    assert c_pos.check(dummy_param_model, model_pos) is True
    assert c_pos.check(dummy_param_model, model_neg) is False
    assert c_neg.check(dummy_param_model, model_neg) is True

    suite = constraints_from_config(
        {
            "constraints": [
                {"type": "positive_velocity"},
                {
                    "type": "interface_reflectivity",
                    "interface_index": 0,
                    "phase": "P",
                    "sign": 1,
                    "min_abs_reflectivity": 0.1,
                },
            ]
        }
    )
    assert len(suite.constraints) == 2
    assert isinstance(suite.constraints[1], InterfaceReflectivityConstraint)


def test_joint_likelihood_and_mcmc_recovery_with_twtt():
    """Pluggable InterfaceTWTTObservation integrates with JointInversionTarget, MCMC, and predictive ensemble."""
    model_cfg = {
        "segments": [
            {
                "name": "sediment",
                "top_km": 0.0,
                "bottom_km": {"parameter": "h_sed"},
                "profile": {"type": "constant", "value": {"parameter": "vs_sed"}},
            },
            {
                "name": "basement",
                "top_km": {"parameter": "h_sed"},
                "bottom_km": 10.0,
                "profile": {"type": "constant", "value": 3.2},
            },
        ],
    }
    param = ModelParameterization(
        model_config=model_cfg,
        parameters=(
            ParameterSpec(name="h_sed", initial=0.8, prior=UniformPrior(0.2, 2.5)),
            ParameterSpec(name="vs_sed", initial=1.0, prior=UniformPrior(0.4, 2.0)),
            ParameterSpec(name="log10_h_twtt", initial=0.0, prior=UniformPrior(-0.5, 0.5)),
        ),
    )
    disc = DiscretizationConfig(dz=0.2, zmax=10.0)
    prior = GeophysicalPrior(
        parameterization=param,
        constraints=ConstraintSuite(
            constraints=(
                PositiveVelocityConstraint(),
                InterfaceReflectivityConstraint(interface_index=0, phase="S", sign=1),
            )
        ),
        discretization=disc,
    )

    true_theta = np.array([0.85, 0.95, 0.0])
    true_layered = prior.evaluate(true_theta).layered_model
    periods = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    true_disp = predict_dispersion(true_layered, DispersionRequest(periods=periods))
    true_twtt = predict_interface_twtt(true_layered, InterfaceTWTTRequest(interface_index=0, phases=("P", "S")))

    disp_obs = DispersionObservation(
        periods=periods,
        velocity=true_disp.velocity,
        sigma=np.full_like(periods, 0.03),
    )
    twtt_obs = InterfaceTWTTObservation(
        phases=("P", "S"),
        twtt_s=true_twtt.twtt_s,
        sigma_s=np.array([0.02, 0.04]),
        interface_index=0,
        noise_parameter="log10_h_twtt",
    )

    # Check direct evaluate_joint_likelihood with pluggable terms.
    ll = evaluate_joint_likelihood(true_layered, dispersion=disp_obs, terms=(twtt_obs,))
    assert ll.success
    assert "dispersion" in ll.terms and "twtt" in ll.terms
    assert ll.chi2 == pytest.approx(0.0, abs=1e-12)
    assert ll.n_data == len(periods) + 2

    target = JointInversionTarget(
        prior=prior,
        dispersion=disp_obs,
        extra_observations=(twtt_obs,),
    )

    res = run_metropolis_chain(
        target.log_posterior,
        np.array([0.75, 0.85, 0.0]),
        config=MetropolisConfig(
            n_steps=400,
            burn_in=150,
            thin=2,
            proposal_sigma=np.array([0.04, 0.04, 0.05]),
            bounds=param.bounds(),
        ),
        seed=42,
    )
    samples = res.samples.reshape((-1, 3))
    mean_h = float(np.mean(samples[:, 0]))
    mean_vs = float(np.mean(samples[:, 1]))
    # Posterior means should recover true (h_sed=0.85, vs_sed=0.95) within tight tolerance.
    assert abs(mean_h - 0.85) < 0.06
    assert abs(mean_vs - 0.95) < 0.06

    pred_ens = extract_prediction_ensemble(res.samples, target=target, log_prob=res.log_prob)
    assert pred_ens.dispersion is not None
    assert "twtt" in pred_ens.extra
    np.testing.assert_allclose(pred_ens.extra["twtt"].median, true_twtt.twtt_s, atol=0.05)
