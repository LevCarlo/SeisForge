"""Tests for SDS-to-hvsrpy 3-component HVSR measurement."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
from obspy import Trace, UTCDateTime
import pytest
import xarray as xr
import yaml

from seisforge.ant.ccf.config import StationRecord
from seisforge.cli.main import build_parser
from seisforge.hvsr.measure import (
    Contiguous3CSegment,
    DailyHVSRResult,
    HVSRProcessingConfig,
    aggregate_daily_hvsr,
    extract_contiguous_3c_segments,
    horizontal_definition_to_hvsrpy,
    hvsr_to_period_table,
    hvsrpy_available,
    load_hvsr_measure_config,
    lognormal_curve_stats,
    measure_segments_with_hvsrpy,
    run_hvsr_measure,
)
from seisforge.hvsr.models import HorizontalDefinition
from seisforge.inv.io import read_hv_dat


def _make_station(
    *,
    network: str = "WT",
    station: str = "2001",
    location: str = "00",
    channel: str = "BHZ",
) -> StationRecord:
    return StationRecord(
        network=network,
        station=station,
        location=location,
        channel=channel,
        latitude_deg=23.5,
        longitude_deg=107.0,
        elevation_m=300.0,
        response_state="velocity",
        instrument_model="SEIS-S20",
    )


def _write_sds_3c_day(
    sds_root: Path,
    station: StationRecord,
    utc_date: str,
    *,
    channels: tuple[str, str, str],
    ns: np.ndarray,
    ew: np.ndarray,
    vt: np.ndarray,
    sampling_rate_hz: float,
) -> None:
    d = date.fromisoformat(utc_date)
    year = f"{d.year:04d}"
    doy = f"{d.timetuple().tm_yday:03d}"
    t0 = UTCDateTime(datetime(d.year, d.month, d.day, tzinfo=timezone.utc))

    for ch, arr in zip(channels, (ns, ew, vt)):
        tr = Trace(
            data=np.asarray(arr, dtype=np.float32),
            header={
                "network": station.network,
                "station": station.station,
                "location": station.location,
                "channel": ch,
                "sampling_rate": sampling_rate_hz,
                "starttime": t0,
            },
        )
        out_dir = sds_root / year / station.network / station.station / f"{ch}.D"
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{station.network}.{station.station}.{station.location}.{ch}.D.{year}.{doy}"
        tr.write(str(out_dir / fname), format="MSEED")


def test_extract_contiguous_3c_segments_respects_gaps_and_guard() -> None:
    fs = 10.0
    n = 1000
    x = np.ones(n, dtype=np.float64)
    valid = np.ones(n, dtype=bool)
    valid[300:310] = False  # 10-sample gap
    valid[700:705] = False  # 5-sample gap

    segs = extract_contiguous_3c_segments(
        x,
        x,
        x,
        valid,
        sampling_rate_hz=fs,
        day_start_epoch_s=0.0,
        min_samples=250,
        gap_guard_samples=10,
    )
    # Segment 1: [0, 290) -> 290 >= 250
    # Segment 2: [320, 690) -> 370 >= 250
    # Segment 3: [715, 1000) -> 285 >= 250
    assert len(segs) == 3
    assert [s.n_samples for s in segs] == [290, 370, 285]
    assert np.isclose(segs[0].start_epoch_s, 0.0)
    assert np.isclose(segs[1].start_epoch_s, 32.0)
    assert np.isclose(segs[2].start_epoch_s, 71.5)


def test_extract_contiguous_3c_segments_long_gap_no_int8_overflow() -> None:
    """Regression test: gaps longer than 127 samples with guard >= 100 must stay masked."""
    fs = 50.0
    n = 4000
    x = np.ones(n, dtype=np.float64)
    valid = np.ones(n, dtype=bool)
    valid[1000:1500] = False
    x[1000:1500] = np.nan

    segs = extract_contiguous_3c_segments(
        x,
        x,
        x,
        valid,
        sampling_rate_hz=fs,
        day_start_epoch_s=0.0,
        min_samples=500,
        gap_guard_samples=100,
    )
    assert len(segs) == 2
    assert [s.n_samples for s in segs] == [900, 2400]
    for seg in segs:
        assert np.all(np.isfinite(seg.ns))
        assert np.all(np.isfinite(seg.ew))
        assert np.all(np.isfinite(seg.vt))


def test_lognormal_stats_and_period_table_contract() -> None:
    freq = np.array([0.5, 1.0, 2.0, 4.0])
    curves = np.array(
        [
            [2.0, 4.0, 2.0, 1.0],
            [2.0 * np.exp(0.2), 4.0 * np.exp(0.2), 2.0 * np.exp(0.2), 1.0 * np.exp(0.2)],
            [2.0 * np.exp(-0.2), 4.0 * np.exp(-0.2), 2.0 * np.exp(-0.2), 1.0 * np.exp(-0.2)],
        ]
    )
    med, log_std, lo, hi, lin_std = lognormal_curve_stats(curves)
    np.testing.assert_allclose(med, [2.0, 4.0, 2.0, 1.0], rtol=1e-12)
    np.testing.assert_allclose(log_std, np.full(4, 0.2), rtol=1e-12)
    np.testing.assert_allclose(lo, med * np.exp(-0.2), rtol=1e-12)
    np.testing.assert_allclose(hi, med * np.exp(0.2), rtol=1e-12)
    np.testing.assert_allclose(lin_std, med * np.sinh(0.2), rtol=1e-12)

    periods, hv_p, sig_p = hvsr_to_period_table(freq, med, lin_std, freq_min_hz=1.0, freq_max_hz=4.0)
    np.testing.assert_allclose(periods, [0.25, 0.5, 1.0], rtol=1e-12)
    np.testing.assert_allclose(hv_p, [1.0, 2.0, 4.0], rtol=1e-12)
    assert np.all(sig_p > 0.0)


def test_aggregate_daily_hvsr_single_day_fallback_and_window_mode() -> None:
    st = _make_station()
    freq = np.array([0.5, 1.0, 2.0])
    day1 = DailyHVSRResult(
        utc_date="2026-03-10",
        frequency_hz=freq,
        hv_median=np.array([2.0, 5.0, 1.5]),
        hv_log_std=np.array([0.1, 0.15, 0.12]),
        n_windows_total=20,
        n_windows_valid=18,
        peak_frequency_hz=1.0,
        peak_amplitude=5.0,
        window_amplitudes=np.array(
            [
                [1.8, 4.5, 1.4],
                [2.2, 5.5, 1.6],
            ]
        ),
    )

    res_single = aggregate_daily_hvsr(
        st,
        [day1],
        horizontal_definition=HorizontalDefinition.SUM,
        method="traditional",
        aggregation="daily",
    )
    assert res_single.sigma_source == "intra_day_fallback"
    assert np.all(res_single.hv_linear_std > 0.0)

    res_win = aggregate_daily_hvsr(
        st,
        [day1],
        horizontal_definition=HorizontalDefinition.SUM,
        method="traditional",
        aggregation="window",
    )
    assert res_win.sigma_source == "pooled_window_lognormal"
    assert res_win.peak_frequency_hz == 1.0


def test_horizontal_definition_mapping() -> None:
    assert horizontal_definition_to_hvsrpy(HorizontalDefinition.SUM) == "total_horizontal_energy"
    assert horizontal_definition_to_hvsrpy(HorizontalDefinition.MEAN) == "quadratic_mean"


@pytest.mark.skipif(not hvsrpy_available(), reason="hvsrpy not installed")
@pytest.mark.parametrize("method", ["traditional", "diffuse_field"])
@pytest.mark.parametrize(
    ("hdef", "expected_ratio"),
    [
        (HorizontalDefinition.SUM, 5.0),
        (HorizontalDefinition.MEAN, 5.0 / np.sqrt(2.0)),
    ],
)
def test_hvsrpy_adapter_matches_analytic_constant_ratio(
    method: str,
    hdef: HorizontalDefinition,
    expected_ratio: float,
) -> None:
    """Analytic check: H_N = 3*s(t), H_E = 4*s(t), V = s(t) => H/V = 5 (SUM) or 5/sqrt(2) (MEAN)."""
    rng = np.random.default_rng(42)
    fs = 20.0
    n_samples = int(12 * 30.0 * fs)  # 12 windows of 30 s
    base = rng.standard_normal(n_samples)
    seg = Contiguous3CSegment(
        ns=3.0 * base,
        ew=4.0 * base,
        vt=base,
        dt_s=1.0 / fs,
        start_epoch_s=0.0,
    )
    proc = HVSRProcessingConfig(
        method=method,
        horizontal_definition=hdef,
        window_length_s=30.0,
        freq_min_hz=0.5,
        freq_max_hz=8.0,
        n_frequencies=60,
        sta_lta_enabled=False,
        fdwra_enabled=False,
        aggregation="daily",
        min_windows_per_day=5,
    )
    day_res = measure_segments_with_hvsrpy([seg], proc, utc_date="2026-03-10")
    assert day_res.is_valid
    assert day_res.n_windows_valid == 12
    # Ratio of identically scaled broadband signals is exact across the smoothed band;
    # 1e-4 accounts only for floating-point FFT/smoothing roundoff.
    np.testing.assert_allclose(day_res.hv_median, expected_ratio, rtol=1e-4)


@pytest.mark.skipif(not hvsrpy_available(), reason="hvsrpy not installed")
def test_end_to_end_sds_pipeline_and_inv_dat_roundtrip(tmp_path: Path) -> None:
    sds_root = tmp_path / "sds"
    out_dir = tmp_path / "out"
    fs = 20.0
    # 10 minutes per day is enough for 10 windows of 60 s.
    n_samples = int(10 * 60 * fs)

    st_nez = _make_station(station="2001", channel="BHZ")
    st_12z = _make_station(station="2031", channel="BHZ")

    rng = np.random.default_rng(123)
    for d_idx, utc_date in enumerate(("2026-03-10", "2026-03-11")):
        scale_day = 1.0 + 0.08 * d_idx
        for st, chs in ((st_nez, ("BHN", "BHE", "BHZ")), (st_12z, ("BH1", "BH2", "BHZ"))):
            t = np.arange(n_samples) / fs
            # Broadband background + synthetic 2 Hz horizontal resonance.
            vt = rng.standard_normal(n_samples)
            res_sig = 3.0 * scale_day * np.sin(2.0 * np.pi * 2.0 * t + 0.3 * d_idx)
            ns = rng.standard_normal(n_samples) + res_sig
            ew = rng.standard_normal(n_samples) + 0.5 * res_sig
            _write_sds_3c_day(
                sds_root,
                st,
                utc_date,
                channels=chs,
                ns=ns,
                ew=ew,
                vt=vt,
                sampling_rate_hz=fs,
            )

    station_csv = tmp_path / "stations.csv"
    station_csv.write_text(
        "network,station,location,channel,latitude_deg,longitude_deg,elevation_m,response_state,instrument_model\n"
        "WT,2001,00,BHZ,23.71,106.55,268.0,velocity,SEIS-S20\n"
        "WT,2031,00,BHZ,23.56,106.80,717.0,velocity,SEIS-S20\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "hvsr.yml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "input": {
                    "sds_root": str(sds_root),
                    "station_table": str(station_csv),
                    "sampling_rate_hz": fs,
                    "response_state": "velocity",
                },
                "processing": {
                    "method": "traditional",
                    "horizontal_definition": "sum",
                    "window_length_s": 60.0,
                    "freq_min_hz": 0.5,
                    "freq_max_hz": 8.0,
                    "n_frequencies": 50,
                    "sta_lta_enabled": False,
                    "fdwra_enabled": False,
                    "aggregation": "daily",
                    "min_windows_per_day": 5,
                    "sigma_floor": 0.02,
                },
                "output": {
                    "dir": str(out_dir),
                    "overwrite": False,
                    "export_inv_dat": True,
                },
                "run": {
                    "start_date": "2026-03-10",
                    "end_date": "2026-03-11",
                    "max_workers": 1,
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = load_hvsr_measure_config(cfg_path)
    summary = run_hvsr_measure(cfg)
    assert len(summary.results) == 2
    assert len(summary.failed_stations) == 0
    assert summary.summary_csv_path is not None and summary.summary_csv_path.exists()

    # Check both BHN/BHE/BHZ and BH1/BH2/BHZ were resolved and peaked near 2 Hz.
    by_sta = {r.station.station: r for r in summary.results}
    assert by_sta["2001"].channels is not None and by_sta["2001"].channels.label == "BHN/BHE/BHZ"
    assert by_sta["2031"].channels is not None and by_sta["2031"].channels.label == "BH1/BH2/BHZ"
    for sta_code in ("2001", "2031"):
        assert 1.7 <= by_sta[sta_code].peak_frequency_hz <= 2.3
        assert by_sta[sta_code].n_days_valid == 2

        nc_path = out_dir / f"WT.{sta_code}.hvsr.nc"
        with xr.open_dataset(nc_path) as ds:
            assert ds.attrs["horizontal_definition"] == "sum"
            assert ds.attrs["hvsrpy_version"] != "not installed"
            assert ds.attrs["config_hash"] == cfg.config_hash
            assert ds["daily_hv_median"].shape == (2, 50)

        dat_path = out_dir / "inv_dat" / f"WT.{sta_code}.hv.dat"
        obs = read_hv_dat(dat_path)
        assert obs["periods"].size == 50
        assert np.all(np.diff(obs["periods"]) > 0.0)
        assert np.all(obs["sigma"] >= 0.02)

    # Existing output protection when overwrite=False.
    with pytest.raises(FileExistsError):
        run_hvsr_measure(cfg)

    # CLI execution with --overwrite succeeds.
    parser = build_parser()
    args = parser.parse_args(["hvsr", "measure", "-c", str(cfg_path), "--overwrite"])
    assert args.func(args) == 0
