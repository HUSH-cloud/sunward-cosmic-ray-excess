# Sunward cosmic-ray excess

Reproducibility package for *Sunward Cosmic-Ray Excess in the Hours Before ICME-Associated Disturbances Reach Earth* by Zongyuan Ge, Jundong Zhong, Haoyang Li, Wei Zhou, and Zhaoming Wang.

The analysis compares broad sunward and transverse sectors of the cosmic-ray arrival distribution before disturbances associated with interplanetary coronal mass ejections (ICMEs). It distinguishes event-aligned measurements from a retrospective hourly forecast experiment. The forecast target is the arrival of the disturbance at Earth. The models do not predict the strength of the subsequent storm.

[Release 1.1.0](https://github.com/HUSH-cloud/sunward-cosmic-ray-excess/releases/tag/v1.1.0) · [Input dictionary and source credits](DATA.md) · [Citation](CITATION.cff) · [File checksums](SHA256SUMS)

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
```

The primary driver checks the matched samples, the earlier Nagoya observations, and the independent shock clock. The secondary driver fits hourly models, evaluates post-arrival associations, and runs the day-ahead storm comparison. Bootstrapping can take several minutes. The final check compares derived outputs with the release tables. It also verifies the input hashes. Generated files stay under `build/`.

The channel-level decomposition, detector checks and candidate screening start one step earlier in the processing chain. Their tabulated outputs are included. To rerun those steps from telescope files, follow [the provider and reconstruction instructions](DATA.md#reconstructing-instrument-inputs).

## Additional validation

See [the validation design](VALIDATION.md) for the initial scope and [input details](DATA.md#validation-inputs). The additional checks combine historical Nagoya observations and geomagnetic sudden commencements in 1980–2000, detector support, independent spacecraft times, magnetic geometry and a past-only alert threshold. The later transport diagnostics and extra shock comparison are explicitly exploratory. The spacecraft and historical samples have different event definitions.

The last four analyses read the released tables and write only to the specified output directory. Run them in the order shown. Instrument-level reconstruction from external records is optional. For the additional timing data, see the Ebro Observatory attribution and CC BY-NC 4.0 terms in DATA.md. The original software license does not cover these observations.

## Reproduce the figures

```sh
for script in figures/fig0*.py
do
    python "$script" build/figures
done
```

These commands render the six vector PDFs from the frozen tables in `results/`. The scripts use the bundled STIX fallback if Times is unavailable. Font substitution can affect dimensions slightly. No figure is used as an input to another analysis.

| Display | Script or source | Data in this release |
| --- | --- | --- |
| Figure 1, observing geometry | `figures/fig01_geometry.py` | Schematic, drawn from geometry only |
| Figure 2, superposed epochs | `figures/fig02_epoch.py` | `epoch_parts.csv`, `epoch_intervals.csv` |
| Figure 3, individual contrasts and timing | `figures/fig03_timing.py` | `paired_contrasts.csv`, `sunward_muon_contrast_results.json` |
| Figure 4, shock properties and sector projections | `figures/fig04_transport.py` | `validation/validation.json`, `validation/transport.json` |
| Figure 5, partial rank associations | `figures/fig05_response.py` | `response_ranks.csv`, `intensity_physics.json` |
| Figure 6, paired forecast differences | `figures/fig06_forecast.py` | `short_lead_forecast_icme_strict.json` |
| Table 1, hourly predictors | `src/secondary/forecast_short_lead_events.py` and its feature builders | `data/secondary/selected_muon_features.json` |
| Table 2, feature comparisons | `analysis/arrival_ablation.py` | `arrival_ablation.json` |
| Table A1, directional screening | `src/secondary/reproduce_directional_event_analyses.py` | `muon_screening_table.csv` |

## Interpreting the checks

* The primary epoch contrast pools all usable events and references separately. The individual-event display subtracts the mean of each event's own usable references. These estimators can differ when records are missing.
* The five-day sample contains 140 isolated ICME-associated arrivals. The stricter seven-day series starts with 90 events. The historical Nagoya sample includes 55 eligible disturbances before the muon coverage cut. Each cutoff has its own valid count.
* The hourly forecast benchmark uses the full set of eligible decision hours. Event coverage counts distinct arrivals with at least one alert. Precision uses alerted hours as its denominator. The first forecast window includes the arrival hour. A separate count excludes such alerts.
* The ICME forecast and feature comparisons are exploratory. The tables include the preselected all-arrival target and other comparison targets. Undefined statistics in archived JSON files are stored as null.

## Citation and permitted use

Cite [this version](CITATION.cff) and the [original data providers](DATA.md) when using these materials. The [MIT license](LICENSE) covers the software. Except for the Ebro-derived historical tables described in DATA.md, the authors' own results and graphics are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Provider conditions continue to apply to third-party content. The original station count files are obtained directly from the operators.
