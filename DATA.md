# Data sources and reconstruction

## Primary inputs

These files are in `data/primary/`. Times are in UTC. All primary measurement series retain their missing observations.

| File or key | Physical quantity, unit and provenance |
| --- | --- |
| `muon_sunward_and_antisunward_contrasts_hourly.parquet` | UTC start of the represented hour (`time`). `E_sun`, `E_antisun` are percentage-point contrasts of weighted, station-corrected channel residuals. The sunward cone is within 45° of the Earth-to-Sun axis. Both cones use the same transverse 60°–120° reference band. Directional GMDN observations cover 2006–2025. [GMDN data](https://hdl.handle.net/10091/0002001448) |
| `nagoya_2001_2005_directional_contrasts_hourly.parquet` | Historical Nagoya 2001–2005 data released by Nagoya University. `E_sun`, `E_sun_unit` (unit common-mode response), `E_antisun`, `E_sun_cone60` (60° cone, 75°–120° transverse band). Same hourly timestamps and percentage units as the four-station outputs. [Provider and data](https://cosray.shinshu-u.ac.jp/crest/DB/Public/main.php) |
| `neutron_monitor_anisotropy_hourly.parquet` | Anisotropy fitted on 17 screened stations. `A0` is the common density term, `Ac` and `As` are equatorial harmonic components, `A1` is their amplitude, and `disp` is the inter-station dispersion (percent units). The field `n_sta` is the number used. `cond` is the dimensionless geometric condition metric employed by the original fit. `A1_legacy`, `A1_low` and their companion columns preserve the comparison with unit density response and the low-cutoff network. The event eligibility gate is `n_sta >= 9` and `cond <= 6`. [NMDB](https://www.nmdb.eu/) |
| `omni_hourly_2001_2026.parquet` | Hourly OMNI, including `Dst` in nT, solar-wind speed `V` in km/s, magnetic field magnitude `B` and components in nT, `Pdyn` in nPa, density `n` in cm⁻³, F10.7 in sfu and sunspot number. The nominal UTC grid extends into 2026. Individual variables end at different dates and contain data gaps. [NASA hourly OMNI](https://doi.org/10.48322/1shr-ht18) |
| `merged_interplanetary_disturbance_arrivals.csv` | UTC `time` is a disturbance arrival. The source and Richardson–Cane association columns distinguish cataloged ICME relations. The full merged table has 932 entries, including 498 associated with an ICME. `rc_icme_start/end` are ejecta boundaries, distinct from the arrival. [Richardson–Cane](https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm) and [NASA DONKI](https://kauai.ccmc.gsfc.nasa.gov/DONKI/) |
| `stream_interfaces.csv` | 341 UTC stream-interface times from the study's hourly OMNI-based selection. These times are used with all merged arrivals in the neighboring-disturbance exclusion rule. |
| `oliveira_interplanetary_shocks_2024.txt` | Original data file `full_shock_list_2024.txt`, unchanged bytes, renamed for attribution. Upstream spacecraft UTS is column 5. Separate ground-response UTM is column 6. 650 events, January 1995 through December 2024. Denny M. Oliveira (2025), *Interplanetary shock data base*. CC BY 4.0. [Version DOI](https://doi.org/10.5281/zenodo.15121223), [method](https://doi.org/10.3389/fspas.2023.1240323) |
| `neutron_monitor_network_selection.json`, `neutron_monitor_calibration_exclusion_dates.csv` | Selection of 17 stations, original coverage and quality thresholds. Dates used to remove ground-level enhancements and neighboring days from station calibration, based on baseline dates in original headers, which can differ by one day from the event date. [Oulu GLE](https://gle.oulu.fi/) |
| `seven_day_icme_auc_full_precision_reference.json` | Full-precision comparator for all 90 seven-day ICME events at their original catalog arrival times, including the near-minus-far contrast and joint block-bootstrap interval reported in the manuscript. |
| `primary_input_hashes.json`, `primary_result_reference.json`, `*_external_input_manifest.json` | SHA-256 checks of the data inputs used in the main analysis, expected numeric results for verification and checksums of the raw data snapshots supplied separately by the observational programs. |

The neutron, OMNI, and muon Parquet tables retain their research grid and units. Their grid lengths and valid observation counts should be kept distinct. Hourly timestamps refer to the beginning of the hour. A decision at 12:30 UTC can use hourly data only through the 11:00–12:00 bin. Group-level AUC is calculated from pooled event scores and eligible control scores. The external-clock test also computes a separate within-event concordance on complete pairs. Data access, terms and acknowledgment requirements follow each provider.

## Secondary inputs

The files under `data/secondary/` support the response and forecast analyses.

* `neutron_monitor_detrended_anomalies_hourly.parquet` contains normalized, detrended station anomalies in percent. Station identifiers, instrument responses, and direction calibration are in `network.json`, `instrument.json` and `neutron_monitor_diurnal_calibration.json`.
* `muon_anisotropy_and_field_aligned_contrasts_hourly.parquet` contains the fitted directional components, amplitude and field-aligned contrast in percent units. The stored deficit `D_mu` has the opposite sign to the field-aligned excess. `selected_muon_features.json` records the training-period selection.
* `omni_imf_hourly.parquet` includes near-Earth interplanetary magnetic field components in geocentric solar ecliptic and geocentric solar magnetospheric coordinates (nT). NASA OMNI is the source of the space and geomagnetic series. The Dst index originates at [WDC for Geomagnetism, Kyoto](https://wdc.kugi.kyoto-u.ac.jp/dstdir/).
* The catalog and solar-wind tables are frozen inputs to the analysis. See the [Richardson–Cane data record](https://doi.org/10.7910/DVN/C2MHTH) and the live sources in the dictionary above. The upstream shock list is distributed separately under its original CC BY 4.0 license.

## Reconstructing instrument inputs

The following two optional commands reconstruct the hourly network inputs. The external raw observations are under the terms of their respective operators and must be acquired separately. In the examples, replace the five `external/...` directories with the reader's downloaded data directories. The two `*_external_input_manifest.json` files in `data/primary/` list every required input file and its SHA-256. Each command compares every numerical column, timestamp and missing-value location in the result against the corresponding bundled intermediate table.

```sh
python src/primary/rebuild_neutron_network.py \
  --historic external/nmdb_history --extension external/nmdb_extension \
  --candidates external/nmdb_candidates --output build/neutron_network
python src/primary/rebuild_muon_observations.py \
  --modern external/gmdn_annual --historic external/nagoya_annual \
  --output build/muon_observations
```

| External input | Data source, format and scope |
| --- | --- |
| `historic`, `extension`, `candidates` for neutron monitors | NMDB hourly pressure-/efficiency-corrected rates as distributed via the NMDB/NEST service. Historic CSVs are `STATION.csv` with UTC time and station rate for 2001–2024. Extension CSVs are `STATION_ext.csv` with `time,rate` from 2025 through August 2026 when available. Candidate series have chronological UTC `time,rate` columns. The input manifest covers 12 historic files, 11 available extensions and 32 candidate files, including candidates rejected by the fixed coverage or instrument criteria. New source revisions and even different CSV serialization can change checksums. The manifest pins the precise snapshot and its serialization. NMDB sample query and station terms are available through [NEST](https://www.nmdb.eu/nest/help.php) and the [station register](https://www.nmdb.eu/station/). |
| `modern` for muons | 80 pressure-corrected GMDN annual files from 2006–2025, labeled `Nagoya_YYYY.txt`, `Hobart_YYYY.txt`, `Kuwait_YYYY.txt` or `SaoMartinho_YYYY.txt` as listed in the manifest. Preserve the provider headers and raw file bytes. Source citation: GMDN collaboration, Global Muon Detector Network (GMDN) data. [Data record](https://hdl.handle.net/10091/0002001448) and [archive and terms](https://cosray.shinshu-u.ac.jp/crest/DB/Public/main.php). |
| `historic` for muons | Six Nagoya University legacy-format annual files `nag01.txt` through `nag06.txt`. The 2006 overlap supplies the conversion and channel-label check. The historical event sample stops after 2005. [Nagoya data, access and documentation](https://cosray.shinshu-u.ac.jp/crest/DB/Public/main.php). |

The neutron network is reselected with the original fixed cuts after excluding the KIEL2 test stream and the co-located KIEL series. On the pinned snapshot, 17 stations survive. The tested build reconstructed all 224,976 hourly rows with a maximum numerical difference of zero. Rebuilding the muon series from both sets of annual files gave 169,151 valid sunward-contrast hours in the modern network and 22,194 in the older Nagoya record, with a maximum numerical difference of zero for every packaged contrast column. Published UTC grid hours outside instrument coverage have missing values. The code constructs each instrument's hourly quantities and the paper's main event comparisons. It consumes the supplied OMNI and merged event tables. It does not regenerate NASA's OMNI product, interpret solar-wind shocks from single-spacecraft plasma measurements, or re-derive the original catalog entries. The original data providers retain their respective rights and conditions.

For the channel-level checks, use the same annual GMDN files. The driver creates intermediate files in a temporary directory and copies out the result tables.

```sh
python src/secondary/reproduce_directional_event_analyses.py --data data --raw-gmdn external/gmdn_annual --output build/directional --analysis all
```

## Credits and rights

We acknowledge the NMDB database (www.nmdb.eu), founded under the European
Union's Seventh Framework Programme (contract no. 213007), for providing data. The neutron
monitor data from Thule, Inuvik, Newark/Swarthmore, Fort Smith, Peawanuck, and
Nain are provided by the University of Delaware Department of Physics and
Astronomy and the Bartol Research Institute. The neutron monitor data from
South Pole are provided by the University of Wisconsin, River Falls. Athens
neutron monitor data were kindly provided by the Physics Department of the
National and Kapodistrian University of Athens. Kerguelen neutron monitor data
were kindly provided by Observatoire de Paris and the French polar institute
(IPEV), France. Jungfraujoch neutron monitor data were kindly provided by the
Physikalisches Institut, University of Bern, Switzerland, with operations supported by the International Foundation High Altitude Research Stations Jungfraujoch and Gornergrat. Mexico City neutron
monitor data were kindly provided by the Cosmic Ray Group, Geophysical
Institute, National Autonomous University of Mexico (UNAM), Mexico. We thank the Polar Geophysical Institute (Apatity) and the Sodankylä Geophysical Observatory of the University of Oulu (Oulu, https://cosmicrays.oulu.fi/) for operating their monitors. The Institute of Experimental Physics of the Slovak Academy of Sciences operates Lomnický Štít, with support from the Slovak Research and Development Agency (project no. 51-053805). We thank the Rome cosmic-ray observatory (Studio Variazioni Intensità Raggi Cosmici) of the Italian National Institute for Astrophysics and Roma Tre University. We also thank the Pushkov Institute of Terrestrial Magnetism, Ionosphere and Radio Wave Propagation (Moscow) and the Institute of Ionosphere of Kazakhstan (Almaty). The Global Muon Detector Network data are provided by the GMDN collaboration and Shinshu University, and the earlier Nagoya multidirectional muon telescope data by Nagoya University. We acknowledge the OMNIWeb service and OMNI data from the Space Physics Data Facility at NASA's Goddard Space Flight Center, the World Data Center for
Geomagnetism, Kyoto, for the Dst index, and the DONKI and Oulu ground-level enhancement database teams for maintaining open data services.

The MIT license covers software. The authors license their own derived results and figures under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This grant applies only to rights held by the authors. Source observations and external catalogs retain their respective terms. Cite their producers and obtain station files directly from the providers. No raw station count files are redistributed.

## Validation inputs

The validation inputs in `data/validation/` are derived observations and matching records. The station files remain with the source institutions.

* `gmdn_pairs.csv` is an exact copy of the five-day ICME pairing generated by the primary driver. UTC values in `arrival_utc` and `reference_utc` are the original catalog and matched control clocks.
* `station_windows.csv` contains event minus control differences in percentage points. Columns sharing a prefix use matched valid hours. The two columns ending in `_full` and `_test` give the network and the corresponding variant. The Brazilian component is an additive term in the network mean. Its value differs from the change on omitting and renormalizing that station. Station weight fractions are dimensionless.
* `viewing_response.csv` contains the sector difference of the direction cosines (lx, ly, lz), the measured contrast and two motion sensitivity series. The three signals are in percentage points. The sensitivity calculation assumes unit directional response, radial solar wind speed in km/s, orbital speed 30 km/s, spectral index 2.7 and light speed 299792.458 km/s. The mask for solar wind availability is common to both sensitivity series.
* `historical_windows.csv` contains derived Nagoya six-hour means and signed day offsets from each retained sudden commencement. Missing entries indicate insufficient data. The same-day row contains the event. The columns final, gap1, gap48, unit and anti give the main quantity, earlier cutoffs by 1 and 48 hours, unit station response and antisunward contrast. `source_files.json` lists source checksums.
* The [Cosmic Ray Section, Solar-Terrestrial Environment Laboratory, Nagoya University](https://cosray.shinshu-u.ac.jp/crest/DB/Public/Archives/Nagoya_OLD.php) supplied the historical muon telescope measurements. See the [instrument and format document](https://cosray.shinshu-u.ac.jp/crest/DB/Public/Archives/nag_dbtext22.pdf), including the 1979 system change, acknowledgments and request to send a copy of publications. Modern data are from the GMDN collaboration, Global Muon Detector Network (GMDN) data, http://hdl.handle.net/10091/0002001448.
* The [International Service of Rapid Magnetic Variations, Observatori de l'Ebre](https://obsebre.es/es/variaciones/rapidas) provides definitive SC lists under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This analysis extracts UTC onset times, filters for isolation, matches reference windows and associates derived muon scores. The Ebro-derived records in `historical_windows.csv` and `results/validation/historical_pairs.csv` retain **CC BY-NC 4.0** restrictions. The software license and the license for author-owned results do not supersede these terms. No source catalog files or raw station counts from this reconstruction are bundled.
* The [Oliveira database](https://doi.org/10.5281/zenodo.15121223) provides the shock normal, obliquity, speed, Alfvén Mach number and compression ratios. Processed rows use UTC spacecraft times, speeds in km/s, angles in degrees, and dimensionless ratios. We use the original CC BY 4.0 terms. The shock parameter tests in the main ICME subset and the exploratory check with additional shock dates have different inclusion rules.

To rebuild the validation inputs, place `nag79.txt` through `nag99.txt`, `nag00.txt` and `nag06.txt` in the legacy directory. The 1979 series supplies baseline history. The 2006 data calibrate the format conversion. Download the Ebro final lists `ssc_1979_d.txt` through `ssc_2001_d.txt`, including the boundary years. Preserve the provider files. Use the same modern annual files as for the primary analysis.

```sh
python analysis/rebuild_validation_inputs.py --modern external/gmdn_annual --old external/nagoya_annual --ssc external/ebro --output build/source
python analysis/rebuild_projection_inputs.py --modern external/gmdn_annual --output build/source
```

The five files generated by the primary and instrument drivers can be compared with the copies in `data/validation/`. Calendar blocks are indexed relative to 2001-01-01 UTC, extending backward for the historical sample. The historical means and counts test the sign in a different set of disturbance markers. They do not assign an ICME origin to historical ground disturbances. Rolling forecast files contain probabilities, past-only thresholds, binary decisions and their associated UTC hours. The first year is a warm-up period for thresholds. The no-history model removes the two arrival-history predictors while retaining the same risk set.

## Forecast follow-up

All new tables are in `results/forecast/`. The time zone is UTC. Dates denote the start of hourly intervals, lead is an integer difference between the start of a decision hour and the start of an arrival hour. Probabilities and coverage changes are fractions. Multiply by 100 for percent and percentage-point plots.

| File | Interpretation |
| --- | --- |
| `event_leads.csv` | One row per arrival and percentile. Largest lead with an eligible decision, active alert or new start. Zero means none in the 12-hour window. |
| `lead_profile.csv` | Denominators require an opportunity at least as early as each minimum lead. Counts refer to distinct arrivals. Paired changes use 27-day resampling. The simultaneous limits cover the 96 specified coverage comparisons jointly. |
| `alert_burden.csv` | Hours under warning, hourly precision, eligible consecutive hour pairs, true and false starts, false starts per 1,000 adjacent eligible decisions. The final three fields repeat the paired rate difference and its pointwise interval for each model at the same threshold. |
| `calibration.json`, `annual_calibration.csv`, `reliability.csv` | Original and updated Brier scores, observational logistic calibration intercept and slope, past-only annual coefficients, and probability bins including their left edges. Conditional intervals do not refit models. |
| `frozen_models.json` | Ordered feature names, training means, standard deviations with a numerical floor, coefficients and intercept. Probability is the logistic transform of the linear predictor on standardized inputs. The rolling percentile history is in `results/validation/rolling_scores.csv`. |
| common_arrivals.csv | One row per arrival hour eligible in all four fixed windows. Each binary column gives coverage by the baseline or full model at the indicated offset in hours. |
| rolling_ablation.csv | One row per evaluable arrival hour. The first column after the timestamp counts valid decisions. Four binary fields record active alerts for the baseline and for the addition of the sunward contrast, the other four quantities or all five. |
| forecast_sensitivity.json | Paired common-event gains and rolling predictor comparisons. Coverage is a fraction, false starts are counts and changes in false-start rates are per 1,000 consecutive eligible hour pairs. Intervals are pointwise. |
| `coverage_2026.json` | Actual availability in the archived time grid. Empty muon observations must never be counted as forecasts or failures. |
| `neutron_scores.csv`, `neutron_events.csv`, `neutron_summary.json` | Separate 2026 comparison of the 25-variable baseline with the baseline plus two neutron-monitor features. An empty event flag denotes no eligible decision. |
| `noon_pairs.csv` | Signed neutron noon harmonic at events and weekly references within January–June 2026. Values are in percent units. The paired differences are in percentage points. |

The [pressure-corrected GMDN listing](https://cosray.shinshu-u.ac.jp/crest/DB/Public/Archives/GMDN_Correct.php) and [uncorrected listing](https://cosray.shinshu-u.ac.jp/crest/DB/Public/Archives/GMDN_Uncorrect.php) ended in 2025 when checked on 13 December 2026. The [Nagoya alternate archive](http://iugonet0.nipr.ac.jp/data/gmdn/nag/) ended in 2024. The optional future replay requires authentic pressure-corrected `Nagoya_2026.txt`, `Hobart_2026.txt` and `SaoMartinho_2026.txt` in addition to the 80 files used to validate previous calibration. The original exclusion of the reoriented Kuwait detector remains in effect. Retain original file headers. Follow each provider's terms. These raw files are not redistributed here.

The Richardson–Cane snapshot included entries through 3 July 2026. Its source HTML SHA-256 was `f6f22e3b47805f86149f885424fc4ef095f5863d224a11a13972318e47abcb83`. The 17 January–June associated arrival hours agree with the merged event table. The neutron observations are the same network fit in the earlier release. Time coverage does not imply that labels were previously unseen.

## Additional tables for the revised manuscript

* `results/sector_intervals.csv` lists six-hour means and pointwise 95% intervals for the sunward and transverse residual changes in percentage points. Each row reports the bin start in hours, two group means, event minus reference, interval limits, counts and sector.
* `results/axis_scores.csv` lists mean ROC AUC at cutoffs 0, 3 and 6 hours on windows valid for both axes. The last row is the paired difference, Sun minus field. Its limits are computed from paired draws.
* `results/response_gap.json` records the event and block counts, bootstrap settings, and partial rank correlation for geomagnetic response minus that for Forbush decrease depth, each with southward fraction at fixed peak speed times field magnitude.

* `data/primary/neutron_monitor_stations.csv` documents Table A2. Each row contains a station code, name, selection group, data provider and NMDB station link. The 12 core stations follow BASE_STATIONS in the network reconstruction script. The five additional stations passed screening. The final station list is recorded in neutron_monitor_network_selection.json. Follow the original station links for use and attribution terms.
