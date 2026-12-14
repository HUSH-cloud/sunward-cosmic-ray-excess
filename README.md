# Sunward cosmic-ray excess

Reproducibility package for *Sunward Cosmic-Ray Excess in the Hours Before ICME-Associated Disturbances Reach Earth* by Zongyuan Ge, Jundong Zhong, Haoyang Li, Wei Zhou, and Zhaoming Wang.

The analysis compares broad sunward and transverse sectors of the cosmic-ray arrival distribution before disturbances associated with interplanetary coronal mass ejections (ICMEs). It distinguishes event-aligned measurements from a retrospective hourly forecast experiment. The forecast target is the arrival of the disturbance at Earth. The models do not predict the strength of the subsequent storm.

[Release 1.3.0](https://github.com/HUSH-cloud/sunward-cosmic-ray-excess/releases/tag/v1.3.0) · [Input dictionary and source credits](DATA.md) · [Citation](CITATION.cff) · [File checksums](SHA256SUMS)

**Version 1.3.0.** This release reproduces all seven figures and documents both main tables and both appendix tables. It adds paired comparisons of viewing axes and geomagnetic responses, sector uncertainties, shared-event and feature sensitivity checks, and the station list for Table A2. The input observations and event catalog are unchanged from 1.2.1.

**Catalog correction in 1.2.1.** We restored the nonzero-padded ejecta date for 4 September 2024. The isolated event samples and their measurements are unchanged. Please use this release for the corrected continuous forecast labels, including the 111 evaluable arrivals in the rolling test. [Details](FORECAST_PROTOCOL.md#catalog-correction)

## Reproduce from the supplied hourly observations

Use Python 3.10 on macOS or Linux. The tested interpreter was CPython 3.10.11. Run the commands from the repository root. The drivers create symbolic links in temporary directories. No network access or private credentials are needed after the dependencies are installed. The source includes technical comments in Chinese. The commands below describe the complete workflow in English.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python tests/verify.py
python src/primary/reproduce_primary_results.py --output build
python analysis/epoch_intervals.py . build
python analysis/event_consistency.py . build
python analysis/response_ranks.py . build
python analysis/arrival_ablation.py . build
python src/secondary/reproduce_secondary_analyses.py --analysis all --data data --output build
python tests/verify.py --recomputed build
python analysis/geometry_validation.py build/validation
python analysis/transport_diagnostics.py build/validation
python analysis/projection_controls.py build/validation
python analysis/rolling_alerts.py build/validation
python tests/verify_validation.py build/validation
python analysis/alert_evaluation.py build/forecast
python analysis/transfer_check.py build/forecast
python analysis/forecast_sensitivity.py build/forecast
python tests/verify_forecast.py build/forecast
```

The primary driver checks the matched samples, the earlier Nagoya observations, and the independent shock clock. The secondary driver fits hourly models, evaluates post-arrival associations, and runs the day-ahead storm comparison. Bootstrapping can take several minutes. The final check compares derived outputs with the release tables. It also verifies the input hashes. Generated files stay under `build/`.

The channel-level decomposition, detector checks and candidate screening start one step earlier in the processing chain. Their tabulated outputs are included. To rerun those steps from telescope files, follow [the provider and reconstruction instructions](DATA.md#reconstructing-instrument-inputs).

## Forecast follow-up

[Design and analysis history](FORECAST_PROTOCOL.md) · [Output dictionary](DATA.md#forecast-follow-up)

The 2018–2025 follow-up distinguishes an hour under warning from a new warning after an eligible quiet hour. It reports paired changes for all 96 combinations of minimum lead, threshold and alert definition, with both pointwise and simultaneous coverage intervals. The calibration audit uses the original hourly scores. Annual logistic recalibration is a separate diagnostic and does not alter the alert benchmark.

**2026 status.** The public GMDN annual data needed for the original muon forecast were not available in the first half of 2026 in this snapshot. No muon performance estimate is reported for this period. The archive includes an exploratory check with a separate neutron-monitor noon harmonic model over January–June 2026. The input archive already contained these observations and event labels. This exercise is neither a prospective trial nor a substitute for the missing muon measurements.

To test the raw-data replay now, use the original 80 annual files and the following command. The 2025 run reconstructs the first half of that year and checks all eligible probabilities and decisions against the frozen scores.

```sh
python analysis/replay_gmdn.py --raw external/gmdn_annual --year 2025 --output build/replay
```

For January–June 2026, first check that the detector geometry, channel conventions and provider corrections remain applicable. Add the three corresponding annual pressure-corrected files named in DATA.md. Run the same command with `--year 2026`. A missing year produces an error. This optional command fixes the coefficients, timing and original percentile rule and uses the archived Richardson–Cane, OMNI and risk-set snapshot. It is a historical replay, not a real-time feed. Drawing figures from the supplied data requires no external annual files.

## Additional validation

See [the validation design](VALIDATION.md) for the initial scope and [input details](DATA.md#validation-inputs). The additional checks combine historical Nagoya observations and geomagnetic sudden commencements in 1980–2000, detector support, independent spacecraft times, magnetic geometry and a past-only alert threshold. The later transport diagnostics and extra shock comparison are explicitly exploratory. The spacecraft and historical samples have different event definitions.

The additional analyses read the released tables and write only to the specified output directory. Run them in the order shown. Instrument-level reconstruction from external records is optional. For the additional timing data, see the Ebro Observatory attribution and CC BY-NC 4.0 terms in DATA.md. The original software license does not cover these observations.

## Additional results for the revised manuscript

To reproduce the two sector intervals from the 80 original GMDN annual files, run the following command after following the instrument instructions in DATA.md.

```sh
python analysis/sector_intervals.py . build external/gmdn_annual
```

The script verifies file hashes and recovers both hourly sectors, then draws 2,000 samples of 27-day blocks using the same seed as the net contrast. The comparison of the Sun and field axes uses only windows with both scores. The response analysis above also estimates the difference between two partial rank correlations by reranking each paired block resample. No external files are required to draw the figures from the supplied tables.

## Reproduce the figures

```sh
for script in figures/fig0*.py
do
    python "$script" build/figures
done
```

These commands render the seven vector PDFs from the frozen tables in `results/`. The scripts use the bundled STIX fallback if Times is unavailable. Font substitution can affect dimensions slightly. No figure is used as an input to another analysis.

| Display | Script or source | Input tables |
| --- | --- | --- |
| Figure 1, observing geometry | `figures/fig01_geometry.py` | Schematic, drawn from geometry only |
| Figure 2, superposed epochs | `figures/fig02_epoch.py` | `sector_intervals.csv`, `epoch_intervals.csv` |
| Figure 3, individual contrasts and timing | `figures/fig03_timing.py` | `paired_contrasts.csv`, `sunward_muon_contrast_results.json` |
| Figure 4, timing, station and sector checks | `figures/fig04_controls.py` | `validation/validation.json`, `axis_scores.csv`, `sunward_muon_contrast_results.json` |
| Figure 5, shock properties and sector projections | `figures/fig05_transport.py` | `validation/validation.json`, `validation/transport.json` |
| Figure 6, partial rank associations | `figures/fig06_response.py` | `response_ranks.csv`, `intensity_physics.json` |
| Figure 7, forecast differences, lead and calibration | `figures/fig07_forecast.py` | `short_lead_forecast_icme_strict.json`, `forecast/lead_profile.csv`, `forecast/reliability.csv`, `forecast/forecast_sensitivity.json` |
| Table 1, hourly predictors | `src/secondary/forecast_short_lead_events.py` and its feature builders | `data/secondary/selected_muon_features.json` |
| Table 2, feature comparisons | `analysis/arrival_ablation.py` and `analysis/forecast_sensitivity.py` | `arrival_ablation.json`, `forecast/forecast_sensitivity.json` |
| Table A1, directional screening | `src/secondary/reproduce_directional_event_analyses.py` | `muon_screening_table.csv` |
| Table A2, station codes and providers | [NMDB station catalog](https://www.nmdb.eu/station/) and `src/primary/rebuild_neutron_network.py` | `data/primary/neutron_monitor_stations.csv` |

## Interpreting the checks

* The primary epoch contrast pools all usable events and references separately. The individual-event display subtracts the mean of each event's own usable references. These estimators can differ when records are missing.
* The five-day sample contains 140 isolated ICME-associated arrivals. The stricter seven-day series starts with 90 events. The historical Nagoya sample includes 55 eligible disturbances before the muon coverage cut. Each cutoff has its own valid count.
* The hourly forecast benchmark uses the full set of eligible decision hours. Event coverage counts distinct arrivals with at least one alert. Precision uses alerted hours as its denominator. The first forecast window includes the arrival hour. A separate count excludes such alerts.
* The ICME forecast and feature comparisons are exploratory. The tables include the preselected all-arrival target and other comparison targets. Undefined statistics in archived JSON files are stored as null.

## Citation and permitted use

Cite [this version](CITATION.cff) and the [original data providers](DATA.md) when using these materials. The [MIT license](LICENSE) covers the software. Except for the Ebro-derived historical tables described in DATA.md, the authors' own results and graphics are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Provider conditions continue to apply to third-party content. The original station count files are obtained directly from the operators.
