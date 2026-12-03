# HVSR Measurement from SDS (`hvsrpy`)

!!! overview "Scope and Architecture"

    `seisforge hvsr measure` measures multi-day, 3-component Horizontal-to-Vertical
    Spectral Ratios (HVSR) directly from the same daily **SDS** MiniSEED archives
    and station tables used by [`seisforge ant ccf`](../ant/ccf.md). Core
    windowing, spectral smoothing, and window rejection are delegated to the
    optional external package [`hvsrpy`](https://hvsrpy.readthedocs.io/en/latest/)
    (GPLv3, installed separately via `pip install "seisforge[hvsr]"` — SeisForge
    does not vendor its source), while SeisForge handles 3C SDS I/O, gap-safe
    slicing, multi-day aggregation, provenance, and inversion-ready exports.

```text
  Stage A 3C SDS (N/E/Z or 1/2/Z) + stations.csv + hvsr.yml
        │  Per-station, per-day reads on exact k/fs grid; gap-free slicing (no zero-padding)
        ▼
  hvsrpy adapter (SeismicRecording3C in memory)
        │  detrend -> split windows -> STA/LTA -> FFT + Konno-Ohmachi -> FDWRA
        ▼
  Multi-day lognormal aggregation (daily | window)
        │
        ├─► <out>/<NET>.<STA>.hvsr.nc         (self-describing NetCDF4 + daily curves)
        ├─► <out>/inv_dat/<NET>.<STA>.hv.dat  (ascending period_s, hv, sigma for seisforge.inv)
        └─► <out>/hvsr_summary.csv            (coordinates, peaks, valid day/window counts)
```

---

## 1. Quick Start

```bash
pip install "seisforge[hvsr]"

# Full station table and date range
seisforge hvsr measure -c hvsr.yml --max-workers 4

# Single station / date smoke test
seisforge hvsr measure -c hvsr.yml --station 2001 --date 2026-03-10 --overwrite
```

Minimal configuration (`hvsr.yml`):

```yaml
input:
  sds_root: /path/to/SDS_50Hz
  station_table: ./stations.csv        # same CSV schema as `seisforge ant ccf`
  sampling_rate_hz: 50.0
  response_state: velocity
  component_sets: [[N, E, Z], [1, 2, Z]]
  gap_guard_s: 2.0

processing:
  method: traditional                  # traditional | diffuse_field
  horizontal_definition: sum           # sum | mean (matches DiffuseFieldSettings)
  window_length_s: 60.0                # >= 10 / f_min recommended
  smoothing_operator: konno_and_ohmachi
  smoothing_bandwidth: 40.0
  freq_min_hz: 0.1
  freq_max_hz: 20.0
  n_frequencies: 200
  sta_lta_enabled: true
  sta_s: 1.0
  lta_s: 30.0
  min_sta_lta_ratio: 0.2
  max_sta_lta_ratio: 3.0
  fdwra_enabled: true
  fdwra_n: 2.0
  fdwra_search_range_hz: [0.2, 15.0]
  aggregation: daily                   # daily | window
  min_windows_per_day: 20
  sigma_floor: 0.05

output:
  dir: /path/to/output/hvsr
  overwrite: false
  export_inv_dat: true
  dat_freq_min_hz: 0.2                 # trim below sensor low-frequency noise floor
  dat_freq_max_hz: 15.0

run:
  start_date: "2026-03-08"
  end_date: "2026-03-22"
  max_workers: 4
```

---

## 2. Physical Conventions & Processing

### 2.1 3C SDS Input and Gap Handling

- **Station table reuse**: Accepts the same CSV as `seisforge ant ccf`
  (`network,station,location,channel,latitude_deg,longitude_deg`, plus optional
  `elevation_m`, `response_state`, `instrument_model`). Given a single vertical
  code such as `BHZ`, the 2-character prefix (`BH`) is combined with
  `component_sets` in order (default `N/E/Z`, falling back to `1/2/Z`).
- **Orthogonal horizontals (`1/2/Z`)**: Both `sum` and `mean` horizontal
  definitions depend only on $P_1 + P_2 = P_N + P_E$, which is rotationally
  invariant; no geographic rotation is required when sensors are orthogonal and
  matched in response.
- **No zero-padding**: Each UTC day is mapped onto the absolute $k/f_s$ grid,
  the joint 3C validity mask is eroded by `gap_guard_s` on both sides of any
  gap, and only contiguous segments at least `window_length_s` long are passed
  to `hvsrpy`. Dead/flat-zero windows are dropped before spectral division.

### 2.2 Horizontal-Component Alignment with Forward Modelling

Observed H/V must use the same horizontal normalization as
[Diffuse-Field H/V](index.md#1-why-hv-is-a-ratio-of-green-functions) to avoid a
systematic $\sqrt{2}$ offset:

| `horizontal_definition` | Formula | `method: traditional` (`hvsrpy`) | `method: diffuse_field` (`hvsrpy`) | Uniform half-space baseline |
| :--- | :--- | :--- | :--- | :---: |
| `sum` *(default)* | $\sqrt{(P_N + P_E) / P_Z}$ | `total_horizontal_energy` | Native diffuse-field curve | $\approx \sqrt{2} \approx 1.41$ |
| `mean` | $\sqrt{(P_N + P_E) / (2 P_Z)}$ | `quadratic_mean` | Native curve $/ \sqrt{2}$ | $\approx 1.0$ |

The chosen `horizontal_definition` is recorded in every NetCDF attribute and
`.hv.dat` header.

### 2.3 Window QC, Multi-Day Aggregation, and Uncertainty

For full algorithmic details of window preprocessing, spectral smoothing,
STA/LTA, and FDWRA, refer to the
[`hvsrpy` documentation](https://hvsrpy.readthedocs.io/en/latest/).

1. **Per-day QC**: Windows are detrended, optionally filtered by time-domain
   STA/LTA (`sta_lta_enabled`), smoothed with Konno–Ohmachi logarithmic
   smoothing (Konno & Ohmachi, 1998), and in `traditional` mode iteratively
   filtered by the frequency-domain window-rejection algorithm (**FDWRA**;
   Cox et al., 2020). Days with fewer than `min_windows_per_day` valid windows
   are marked skipped (`NaN` in `daily_hv_median`).
2. **Multi-day aggregation (`aggregation`)**:
   - `daily` *(default)*: Two-stage lognormal aggregation — geometric mean
     across valid windows within each day, then lognormal statistics across
     valid days (`sigma_source="inter_day_lognormal"`). Robust to single-day
     cultural noise and captures day-to-day site stability. If only one valid
     day exists, uncertainties fall back to that day's intra-day log-std
     (`sigma_source="intra_day_fallback"`).
   - `window`: Pools all valid per-window curves across days and computes
     lognormal statistics over the combined ensemble
     (`sigma_source="pooled_window_lognormal"`, `traditional` mode only).
3. **Lognormal-to-linear uncertainty**: Given lognormal parameters
   $(\mu_{\ln}, \sigma_{\ln})$, the central curve is
   $\text{HV}_{\text{med}} = \exp(\mu_{\ln})$ with $\pm 1\sigma$ bounds
   $\exp(\mu_{\ln} \pm \sigma_{\ln})$. For Gaussian-likelihood inversion
   consumers (`inv_dat`), the symmetric linear $1\sigma$ half-width is
   $$
   \sigma_{\text{lin}} = \max\!\left(\tfrac{1}{2}\left(e^{\mu_{\ln}+\sigma_{\ln}} - e^{\mu_{\ln}-\sigma_{\ln}}\right),\; \sigma_{\text{floor}}\right)
   = \max\!\left(\text{HV}_{\text{med}}\sinh\sigma_{\ln},\; \sigma_{\text{floor}}\right).
   $$

!!! note "Short-period nodal deployments"
    Keep `window_length_s` $\ge 10 / f_{\min}$ and `lta_s <= window_length_s`
    so STA/LTA does not over-reject clean windows. For 5 Hz nodal sensors,
    trim `dat_freq_min_hz` above the instrument's low-frequency self-noise
    corner (typically $\ge 0.2\text{ Hz}$) before passing `.hv.dat` to inversion.

---

## 3. Output Products & Provenance

Existing files are never overwritten unless `output.overwrite: true` or
`--overwrite` is set.

| Artifact | Path | Contents & Contract |
| :--- | :--- | :--- |
| Station NetCDF4 | `<dir>/<NET>.<STA>.hvsr.nc` | Coords `frequency_hz`, `date`; vars `period_s`, `hv_median`, `hv_log_std`, `hv_linear_std`, `hv_lower_1sigma`, `hv_upper_1sigma`, `daily_hv_median`, `daily_hv_log_std`, `daily_n_windows_{total,valid}`; attrs include `horizontal_definition`, `method`, `aggregation`, `sigma_source`, `peak_frequency_hz`, `peak_amplitude`, `config_hash`, `input_fingerprint`, `hvsrpy_version`, and `software_provenance()`. |
| Inversion `.dat` | `<dir>/inv_dat/<NET>.<STA>.hv.dat` | Three columns `period_s  hv_median  sigma_linear` sorted by strictly ascending `period_s`, directly readable by `seisforge.inv.io.read_hv_dat`, with `#` provenance header. |
| Array summary | `<dir>/hvsr_summary.csv` | One row per station with coordinates, resolved `channels_3c`, valid day/window counts, `peak_frequency_hz`, and `peak_amplitude`. |

Python API reference: [`seisforge.hvsr.measure`](../api/hvsr.md).

---

## References

- Cox, B. R., Cheng, T., Vantassel, J. P., & Manuel, L. (2020). A statistical
  representation and frequency-domain window-rejection algorithm for
  single-station HVSR measurements. *Geophysical Journal International*,
  221(3), 2170–2183.
  [doi:10.1093/gji/ggaa119](https://doi.org/10.1093/gji/ggaa119)
- Konno, K., & Ohmachi, T. (1998). Ground-motion characteristics estimated from
  spectral ratio between horizontal and vertical components of microtremor.
  *Bulletin of the Seismological Society of America*, 88(1), 228–241.
  [doi:10.1785/BSSA0880010228](https://doi.org/10.1785/BSSA0880010228)
- Sánchez-Sesma, F. J., et al. (2011). A theory for microtremor H/V spectral
  ratio: application for a layered medium. *Geophysical Journal International*,
  186(1), 221–225.
  [doi:10.1111/j.1365-246X.2011.05064.x](https://doi.org/10.1111/j.1365-246X.2011.05064.x)
- Vantassel, J. P. `hvsrpy`: A Python package for horizontal-to-vertical
  spectral ratio processing. [https://hvsrpy.readthedocs.io/](https://hvsrpy.readthedocs.io/)
