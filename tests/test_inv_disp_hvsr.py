"""Tests for diffuse-field HVSR integration in single-station inversion."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from seisforge.cli.main import main as cli_main
from seisforge.hvsr import (
    DiffuseFieldPrediction,
    ForwardStatus,
    FrequencyDiagnostic,
    HorizontalDefinition,
    fortran_extension_available,
)
from seisforge.inv import (
    DiffuseFieldHVObservation,
    DiffuseFieldHVRequest,
    DispersionObservation,
    ForwardError,
    LayeredModel,
    config_with_observations,
    dump_yaml,
    evaluate_joint_likelihood,
    extract_prediction_ensemble,
    layering_observable_error,
    load_inversion_input,
    observations_from_config,
    predict_diffuse_field_hv,
    predict_dispersion,
    predict_hv,
    predict_joint,
    read_hv_dat,
    read_hv_dat_header_metadata,
    validate_obs_config,
)
from seisforge.inv.model import ConstantVs, DiscretizationConfig, ParameterizedVsModel, VsSegment
from seisforge.inv.setup import build_inversion_setup


def _two_layer_model() -> LayeredModel:
    return LayeredModel(
        thickness=np.array([0.05, 0.0]),
        vp=np.array([1.2, 3.5]),
        vs=np.array([0.4, 2.0]),
        rho=np.array([1.8, 2.4]),
    )


def test_predict_diffuse_field_hv_sum_vs_mean_and_dispatch():
    model = _two_layer_model()
    periods = np.array([0.2, 0.5, 1.0])
    req_sum = DiffuseFieldHVRequest(
        periods=periods,
        horizontal_definition="sum",
        max_rayleigh_modes=2,
        max_love_modes=2,
        include_body_waves=False,
        solver="native",
    )
    req_mean = DiffuseFieldHVRequest(
        periods=periods,
        horizontal_definition="mean",
        max_rayleigh_modes=2,
        max_love_modes=2,
        include_body_waves=False,
        solver="native",
    )

    pred_sum = predict_diffuse_field_hv(model, req_sum)
    pred_mean = predict_hv(model, req_mean)

    assert pred_sum.observable == "diffuse_field_hvsr"
    assert pred_sum.horizontal_definition == "sum"
    assert pred_mean.horizontal_definition == "mean"
    assert np.allclose(pred_sum.periods, periods)
    assert np.allclose(pred_sum.hv / pred_mean.hv, np.sqrt(2.0), rtol=1e-12)


@pytest.mark.skipif(
    not fortran_extension_available(),
    reason="Compiled Fortran HVSR extension is not available",
)
def test_predict_diffuse_field_hv_fortran_matches_native():
    model = _two_layer_model()
    periods = np.array([0.2, 0.5, 1.0])
    req_native = DiffuseFieldHVRequest(
        periods=periods,
        max_rayleigh_modes=2,
        max_love_modes=2,
        include_body_waves=True,
        solver="native",
    )
    req_fortran = DiffuseFieldHVRequest(
        periods=periods,
        max_rayleigh_modes=2,
        max_love_modes=2,
        include_body_waves=True,
        solver="fortran",
    )

    pred_native = predict_diffuse_field_hv(model, req_native)
    pred_fortran = predict_diffuse_field_hv(model, req_fortran)

    assert pred_fortran.backend == "fortran"
    assert np.allclose(pred_fortran.hv, pred_native.hv, rtol=1e-9, atol=1e-11)


def test_predict_diffuse_field_hv_incomplete_raises_unless_allowed(monkeypatch):
    model = _two_layer_model()
    periods = np.array([0.5, 1.0])

    def fake_predict(elastic_model, frequencies_hz, *, solver, settings=None):
        return DiffuseFieldPrediction(
            frequency_hz=frequencies_hz,
            hvsr=np.array([2.0, 3.0]),
            backend="fake",
            horizontal_definition=HorizontalDefinition.SUM,
            diagnostics=(
                FrequencyDiagnostic(float(frequencies_hz[0]), ForwardStatus.OK),
                FrequencyDiagnostic(
                    float(frequencies_hz[1]),
                    ForwardStatus.INCOMPLETE,
                    message="body wave did not converge",
                ),
            ),
        )

    monkeypatch.setattr("seisforge.hvsr.predict_diffuse_field_hvsr", fake_predict)

    req_strict = DiffuseFieldHVRequest(periods=periods, solver="native", allow_incomplete=False)
    with pytest.raises(ForwardError, match="incomplete"):
        predict_diffuse_field_hv(model, req_strict)

    req_allow = DiffuseFieldHVRequest(periods=periods, solver="native", allow_incomplete=True)
    pred = predict_diffuse_field_hv(model, req_allow)
    assert np.allclose(pred.hv, [2.0, 3.0])


def test_predict_diffuse_field_hv_invalid_status_raises_forward_error(monkeypatch):
    model = _two_layer_model()
    periods = np.array([0.5, 1.0])

    def fake_predict(elastic_model, frequencies_hz, *, solver, settings=None):
        return DiffuseFieldPrediction(
            frequency_hz=frequencies_hz,
            hvsr=np.array([np.nan, 2.0]),
            backend="fake",
            horizontal_definition=HorizontalDefinition.SUM,
            diagnostics=(
                FrequencyDiagnostic(
                    float(frequencies_hz[0]),
                    ForwardStatus.INVALID,
                    message="no valid modes",
                ),
                FrequencyDiagnostic(float(frequencies_hz[1]), ForwardStatus.OK),
            ),
        )

    monkeypatch.setattr("seisforge.hvsr.predict_diffuse_field_hvsr", fake_predict)
    req = DiffuseFieldHVRequest(periods=periods, solver="native", allow_incomplete=True)
    with pytest.raises(ForwardError, match="invalid"):
        predict_diffuse_field_hv(model, req)


def test_diffuse_field_likelihood_spaces_and_noise_scale():
    model = _two_layer_model()
    periods = np.array([0.2, 0.5, 1.0])
    req = DiffuseFieldHVRequest(
        periods=periods,
        max_rayleigh_modes=2,
        max_love_modes=2,
        include_body_waves=False,
        solver="auto",
    )
    true_hv = predict_diffuse_field_hv(model, req).hv
    obs_hv = true_hv * 1.1  # +10% multiplicative perturbation

    # Linear space
    obs_lin = DiffuseFieldHVObservation(
        periods=periods,
        hv=obs_hv,
        sigma=np.full_like(periods, 0.2),
        max_rayleigh_modes=2,
        max_love_modes=2,
        include_body_waves=False,
        space="linear",
    )
    res_lin = evaluate_joint_likelihood(model, hv=obs_lin, hv_noise_scale=2.0)
    assert res_lin.success
    expected_chi2_lin = float(np.sum(((obs_hv - true_hv) / 0.2) ** 2))
    assert np.isclose(res_lin.raw_chi2, expected_chi2_lin)
    assert np.isclose(
        res_lin.loglike,
        -0.5 * expected_chi2_lin / 4.0 - len(periods) * np.log(2.0),
    )

    # Natural log space
    obs_ln = DiffuseFieldHVObservation(
        periods=periods,
        hv=obs_hv,
        sigma=np.full_like(periods, 0.1),
        max_rayleigh_modes=2,
        max_love_modes=2,
        include_body_waves=False,
        space="ln",
    )
    res_ln = evaluate_joint_likelihood(model, hv=obs_ln)
    assert res_ln.success
    expected_chi2_ln = float(np.sum(((np.log(obs_hv) - np.log(true_hv)) / 0.1) ** 2))
    assert np.isclose(res_ln.raw_chi2, expected_chi2_ln)

    # Base-10 log space
    obs_log10 = DiffuseFieldHVObservation(
        periods=periods,
        hv=obs_hv,
        sigma=np.full_like(periods, 0.05),
        max_rayleigh_modes=2,
        max_love_modes=2,
        include_body_waves=False,
        space="log10",
    )
    res_log10 = evaluate_joint_likelihood(model, hv=obs_log10)
    assert res_log10.success
    expected_chi2_log10 = float(np.sum(((np.log10(obs_hv) - np.log10(true_hv)) / 0.05) ** 2))
    assert np.isclose(res_log10.raw_chi2, expected_chi2_log10)

    # Negative HV rejected in log space
    with pytest.raises(ValueError, match="positive"):
        DiffuseFieldHVObservation(
            periods=periods,
            hv=np.array([-1.0, 2.0, 3.0]),
            sigma=np.array([0.1, 0.1, 0.1]),
            space="ln",
        )


def test_read_hv_dat_frequency_axis_and_header_metadata(tmp_path):
    dat_path = tmp_path / "hvsr_freq.dat"
    dat_path.write_text(
        "# horizontal_definition: mean\n"
        "# frequency_hz hv_median sigma\n"
        "0.5 2.5 0.10\n"
        "2.0 4.0 0.20\n"
        "1.0 3.0 0.15\n",
        encoding="utf-8",
    )
    meta = read_hv_dat_header_metadata(dat_path)
    assert meta == {"horizontal_definition": "mean"}

    data = read_hv_dat(dat_path, x_axis="frequency_hz")
    # Frequencies [0.5, 2.0, 1.0] Hz -> periods [2.0, 0.5, 1.0] s -> sorted [0.5, 1.0, 2.0] s
    assert np.allclose(data["periods"], [0.5, 1.0, 2.0])
    assert np.allclose(data["hv"], [4.0, 3.0, 2.5])
    assert np.allclose(data["sigma"], [0.20, 0.15, 0.10])


def test_config_schema_and_header_consistency(tmp_path):
    dat_path = tmp_path / "hvsr.dat"
    dat_path.write_text(
        "# horizontal_definition: mean\n"
        "0.5 3.0 0.1\n"
        "1.0 2.0 0.1\n",
        encoding="utf-8",
    )

    # Valid obs.yaml with hvsr section and forward.hvsr settings
    obs_cfg = {
        "observations": {
            "hvsr": {
                "file": str(dat_path),
                "x_axis": "period_s",
                "space": "ln",
            }
        },
        "forward": {
            "hvsr": {
                "max_rayleigh_modes": 5,
                "max_love_modes": 5,
                "include_body_waves": False,
                "solver": "auto",
            }
        },
    }
    validate_obs_config(obs_cfg)

    inv_cfg = {
        "model": {
            "zmax_km": 0.5,
            "segments": [
                {"name": "layer", "top_km": 0.0, "bottom_km": 0.5, "profile": {"type": "constant", "value": {"parameter": "vs1"}}}
            ],
        },
        "inversion": {
            "parameters": [
                {
                    "name": "vs1",
                    "initial": 1.0,
                    "prior": {"type": "uniform", "bounds": [0.2, 3.0]},
                    "proposal": {"sigma": 0.1},
                }
            ]
        },
    }

    # Auto-adopts horizontal_definition from header when omitted in obs.yaml
    run_cfg, disp_file, hv_file = config_with_observations(
        inv_cfg,
        obs_config=obs_cfg,
        obs_base_dir=tmp_path,
        kind="hvsr",
        require_observations=True,
    )
    assert disp_file is None
    assert hv_file == dat_path
    disp_obs, hv_obs = observations_from_config(run_cfg["observations"])
    assert disp_obs is None
    assert isinstance(hv_obs, DiffuseFieldHVObservation)
    assert hv_obs.horizontal_definition == "mean"
    assert hv_obs.space == "ln"
    assert hv_obs.max_rayleigh_modes == 5

    # Mismatch between header ('mean') and obs.yaml ('sum') must raise ValueError
    obs_cfg_conflict = {
        "observations": {
            "hvsr": {
                "file": str(dat_path),
                "horizontal_definition": "sum",
            }
        }
    }
    with pytest.raises(ValueError, match="conflicts with observations.hvsr.horizontal_definition"):
        config_with_observations(
            inv_cfg,
            obs_config=obs_cfg_conflict,
            obs_base_dir=tmp_path,
            kind="hvsr",
            require_observations=True,
        )

    # Unknown key in observations.hvsr must be rejected by schema
    with pytest.raises(ValueError, match="Unknown key"):
        validate_obs_config({"observations": {"hvsr": {"file": "a.dat", "bad_key": 1}}})


def test_layering_error_and_predictive_in_log_space():
    model = ParameterizedVsModel(
        segments=[
            VsSegment(top=0.0, bottom=0.05, profile=ConstantVs(0.4), name="sed"),
            VsSegment(top=0.05, bottom=0.3, profile=ConstantVs(2.0), name="rock"),
        ]
    )
    disc = DiscretizationConfig(dz=0.05)
    periods = np.array([0.3, 0.6])
    layered = model.to_layered_model(disc)
    req = DiffuseFieldHVRequest(
        periods=periods,
        max_rayleigh_modes=2,
        max_love_modes=2,
        include_body_waves=False,
    )
    true_hv = predict_diffuse_field_hv(layered, req).hv
    obs = DiffuseFieldHVObservation(
        periods=periods,
        hv=true_hv,
        sigma=np.array([0.05, 0.05]),
        max_rayleigh_modes=2,
        max_love_modes=2,
        include_body_waves=False,
        space="ln",
    )
    err = layering_observable_error(model, disc, hv=obs)
    assert err.hv is not None
    assert err.hv.max_abs_difference < 1e-9

    # Check predict_joint with DiffuseFieldHVRequest
    joint_pred = predict_joint(layered, hv_request=req)
    assert joint_pred.hv is not None
    assert np.allclose(joint_pred.hv.hv, true_hv)


def test_cli_disp_hvsr_end_to_end(tmp_path):
    # Synthetic 2-layer model
    true_model = LayeredModel(
        thickness=np.array([0.05, 0.0]),
        vp=np.array([1.6, 4.0]),
        vs=np.array([0.8, 2.0]),
        rho=np.array([2.0, 2.4]),
    )
    disp_periods = np.array([0.2, 0.4, 0.8])
    hvsr_periods = np.array([0.2, 0.5, 1.0])

    disp_pred = predict_dispersion(
        true_model,
        DispersionObservation(
            periods=disp_periods,
            velocity=np.ones_like(disp_periods),
            sigma=np.full_like(disp_periods, 0.05),
        ).request(),
    )
    hvsr_pred = predict_diffuse_field_hv(
        true_model,
        DiffuseFieldHVRequest(
            periods=hvsr_periods,
            horizontal_definition="sum",
            max_rayleigh_modes=2,
            max_love_modes=2,
            include_body_waves=False,
            solver="auto",
        ),
    )

    disp_dat = tmp_path / "disp.dat"
    np.savetxt(
        disp_dat,
        np.column_stack([disp_pred.periods, disp_pred.velocity, np.full_like(disp_periods, 0.05)]),
    )
    hvsr_dat = tmp_path / "hvsr.dat"
    with open(hvsr_dat, "w", encoding="utf-8") as f:
        f.write("# horizontal_definition: sum\n")
        np.savetxt(
            f,
            np.column_stack([hvsr_pred.periods, hvsr_pred.hv, np.full_like(hvsr_periods, 0.1)]),
        )

    inv_yaml = tmp_path / "inv.yaml"
    obs_yaml = tmp_path / "obs.yaml"
    out_dir = tmp_path / "run_out"

    dump_yaml(
        {
            "model": {
                "zmax_km": 0.25,
                "scaling": {
                    "vp": {"method": "constant_vp_vs", "vp_vs": 2.0},
                    "rho": {"method": "brocher2005"},
                },
                "interfaces": [{"name": "base_sed", "depth_km": 0.05, "width_km": 0.0}],
                "segments": [
                    {
                        "name": "sed",
                        "profile": {"type": "constant", "value": {"parameter": "vs_sed"}},
                    },
                    {
                        "name": "rock",
                        "profile": {"type": "constant", "value": {"parameter": "vs_rock"}},
                    },
                ],
            },
            "inversion": {
                "parameters": [
                    {
                        "name": "vs_sed",
                        "initial": 0.82,
                        "prior": {"type": "uniform", "bounds": [0.5, 1.4]},
                        "proposal": {"sigma": 0.05},
                    },
                    {
                        "name": "vs_rock",
                        "initial": 1.95,
                        "prior": {"type": "uniform", "bounds": [1.5, 3.0]},
                        "proposal": {"sigma": 0.1},
                    },
                ]
            },
            "discretization": {"dz": 0.05},
            "sampler": {
                "n_chains": 1,
                "n_steps": 6,
                "burn_in": 2,
                "thin": 1,
                "seed": 42,
            },
        },
        inv_yaml,
    )
    dump_yaml(
        {
            "observations": {
                "dispersion": {"file": disp_dat.name, "wave": "rayleigh", "kind": "phase", "mode": 0},
                "hvsr": {"file": hvsr_dat.name, "x_axis": "period_s", "space": "ln"},
            },
            "forward": {
                "hvsr": {
                    "horizontal_definition": "sum",
                    "max_rayleigh_modes": 2,
                    "max_love_modes": 2,
                    "include_body_waves": False,
                    "solver": "auto",
                }
            },
        },
        obs_yaml,
    )

    rc = cli_main(
        [
            "inv",
            "disp-hvsr",
            "--inv",
            str(inv_yaml),
            "--obs",
            str(obs_yaml),
            "-o",
            str(out_dir),
            "--no-progress",
        ]
    )
    assert rc == 0
    assert (out_dir / "disp_hvsr_mcmc.nc").exists()
    assert (out_dir / "disp_hvsr_vs.nc").exists()
    assert (out_dir / "disp_hvsr_predictive.nc").exists()
    assert (out_dir / "disp_hvsr.log").exists()
    assert (out_dir / "resolved_config.yaml").exists()

    with xr.open_dataset(out_dir / "disp_hvsr_predictive.nc") as ds:
        assert ds.attrs["inversion_kind"] == "disp_hvsr"
        assert ds.attrs["hv_observable"] == "diffuse_field_hvsr"
        assert ds.attrs["hv_horizontal_definition"] == "sum"
        assert ds.attrs["hv_space"] == "ln"
        # Predictive HV must be in linear space (positive and close to observed linear HV)
        pred_hv = ds["hv_predicted_hv"].values
        obs_hv = ds["hv_observed_hv"].values
        assert np.all(np.isfinite(pred_hv))
        assert np.all(pred_hv > 0)
        assert np.allclose(obs_hv, hvsr_pred.hv)

    # Also verify extract_prediction_ensemble directly on the loaded setup
    inp = load_inversion_input(kind="disp_hvsr", inv_file=inv_yaml, obs_file=obs_yaml)
    setup = build_inversion_setup(inp.run_config)
    ens = extract_prediction_ensemble(
        np.array([[0.82, 1.95]]),
        target=setup.target,
    )
    assert ens.hv is not None
    assert np.all(ens.hv.predicted > 0)
