"""End-to-end test for 3-component 50 Hz SDS ambient-noise autocorrelation driver."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
from obspy import Stream, Trace, UTCDateTime
import pytest
import xarray as xr

from seisforge.ant.acf import (
    ACFProcessingConfig,
    apply_zero_lag_taper,
    pick_twtt_in_window,
    run_sds_acf,
)
from seisforge.ant.ccf.config import StationRecord
from seisforge.ant.ccf.io import sds_file_path
from seisforge.ant.ccf.models import BandpassSpec, WhitenSpec


def _write_sds_mseed(
    sds_root: Path,
    station: StationRecord,
    utc_date: str,
    data: np.ndarray,
    fs_hz: float,
) -> Path:
    path = sds_file_path(sds_root, station, date.fromisoformat(utc_date))
    path.parent.mkdir(parents=True, exist_ok=True)
    tr = Trace(
        data=data.astype(np.float32),
        header={
            "network": station.network,
            "station": station.station,
            "location": station.location,
            "channel": station.channel,
            "starttime": UTCDateTime(f"{utc_date}T00:00:00"),
            "sampling_rate": fs_hz,
        },
    )
    Stream([tr]).write(str(path), format="MSEED")
    return path


def _reverberated_noise(n_samples: int, fs_hz: float, twtt_s: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    src = rng.standard_normal(n_samples)
    lag = int(round(twtt_s * fs_hz))
    imp = np.zeros(lag + 1, dtype=np.float64)
    imp[0] = 1.0
    imp[lag] = -0.45  # hard basement -> negative primary peak
    return np.convolve(src, imp, mode="same")


def test_run_sds_acf_3c_50hz_end_to_end(tmp_path: Path):
    """50 Hz 3C SDS archive -> ZZ & HH stacked ACFs recover planted reflectors and save NetCDF."""
    fs_hz = 50.0
    n_samples = int(fs_hz * 600.0)  # 10 min per day (fast unit test)
    sds_root = tmp_path / "sds"
    dates = ("2025-05-01", "2025-05-02")

    sta_z = StationRecord(
        network="XX",
        station="N001",
        location="",
        channel="DPZ",
        latitude_deg=35.0,
        longitude_deg=110.0,
    )
    for d_idx, utc_date in enumerate(dates):
        z_data = _reverberated_noise(n_samples, fs_hz, twtt_s=0.80, seed=10 + d_idx)
        e_data = _reverberated_noise(n_samples, fs_hz, twtt_s=1.60, seed=20 + d_idx)
        n_data = _reverberated_noise(n_samples, fs_hz, twtt_s=1.60, seed=30 + d_idx)
        _write_sds_mseed(sds_root, sta_z, utc_date, z_data, fs_hz)
        _write_sds_mseed(
            sds_root,
            StationRecord(**{**sta_z.__dict__, "channel": "DPE"}),
            utc_date,
            e_data,
            fs_hz,
        )
        _write_sds_mseed(
            sds_root,
            StationRecord(**{**sta_z.__dict__, "channel": "DPN"}),
            utc_date,
            n_data,
            fs_hz,
        )

    cfg = ACFProcessingConfig(
        sampling_rate_hz=fs_hz,
        window_length_s=20.0,
        window_step_s=10.0,
        max_lag_s=3.0,
        cc_type="pcc2",
        bandpass=BandpassSpec(freq_min_hz=1.0, freq_max_hz=12.0),
        whiten=WhitenSpec(
            taper_min_hz=0.5,
            freq_min_hz=1.0,
            freq_max_hz=12.0,
            taper_max_hz=15.0,
            smooth_half_width_hz=2.0,
        ),
        target_twtt_max_s=2.0,
    )

    out_nc = tmp_path / "acf_out.nc"
    res = run_sds_acf(
        sds_root,
        [sta_z],
        config=cfg,
        dates=dates,
        components=("ZZ", "EE", "NN"),
        stack_method="pws",
        output_netcdf=out_nc,
    )

    assert set(res.stacked_acfs) == {"ZZ", "EE", "NN", "HH"}
    assert out_nc.exists()

    # Overwrite protection works.
    with pytest.raises(FileExistsError):
        run_sds_acf(sds_root, [sta_z], config=cfg, dates=dates, output_netcdf=out_nc, overwrite=False)

    # Verify NetCDF provenance & data.
    with xr.open_dataset(out_nc) as ds:
        assert "acf_stack_ZZ" in ds and "acf_stack_HH" in ds
        assert ds.attrs["cc_type"] == "pcc2"
        assert ds.attrs["stack_method"] == "pws"

    # Recover planted negative peaks at 0.80 s (ZZ) and 1.60 s (HH).
    dt_s = 1.0 / fs_hz
    zz_tapered = apply_zero_lag_taper(res.stacked_acfs["ZZ"][0], dt_s, mute_end_s=0.25, taper_width_s=0.15)
    hh_tapered = apply_zero_lag_taper(res.stacked_acfs["HH"][0], dt_s, mute_end_s=0.25, taper_width_s=0.15)
    pk_p = pick_twtt_in_window(zz_tapered, res.lag_s, window_s=(0.45, 1.20), polarity="negative", phase="P")
    pk_s = pick_twtt_in_window(hh_tapered, res.lag_s, window_s=(1.20, 2.00), polarity="negative", phase="S")
    assert abs(pk_p.twtt_s - 0.80) <= dt_s
    assert abs(pk_s.twtt_s - 1.60) <= dt_s
