# Data sources and reconstruction

## Primary inputs

These files are in `data/primary/`. Times are in UTC. All primary measurement series retain their missing observations.

| File or key | Physical quantity, unit and provenance |
| --- | --- |
| `muon_sunward_and_antisunward_contrasts_hourly.parquet` | UTC start of the represented hour (`time`). `E_sun`, `E_antisun` are percentage-point contrasts of weighted, station-corrected channel residuals. The sunward cone is within 45° of the Earth-to-Sun axis. Both cones use the same transverse 60°–120° reference band. Directional GMDN observations cover 2006–2025. [GMDN data](https://hdl.handle.net/10091/0002001448) |
| `nagoya_2001_2005_directional_contrasts_hourly.parquet` | Historical Nagoya 2001–2005 data released by Nagoya University. `E_sun`, `E_sun_unit` (unit common-mode response), `E_antisun`, `E_sun_cone60` (60° cone, 75°–120° transverse band). Same hourly timestamps and percentage units as the four-station outputs. [Provider and data](https://cosray.shinshu-u.ac.jp/crest/DB/Public/main.php) |
| `neutron_monitor_anisotropy_hourly.parquet` | Anisotropy fitted on 17 screened stations. `A0` is the common density term, `Ac` and `As` are equatorial harmonic components, `A1` is their amplitude, and `disp` is the inter-station dispersion (percent units). The field `n_sta` is the number used. `cond` is the dimensionless geometric condition metric employed by the original fit. `A1_legacy`, `A1_low` and their companion columns preserve the comparison with unit density response and the low-cutoff network. The event eligibility gate is `n_sta >= 9` and `cond <= 6`. [NMDB](https://www.nmdb.eu/) |
| `omni_hourly_2001_2026.parquet` | Hourly OMNI, including `Dst` in nT, solar-wind speed `V` in km/s, magnetic field magnitude `B` and components in nT, `Pdyn` in nPa, density `n` in cm⁻³, F10.7 in sfu and sunspot number. The nominal UTC grid extends into 2026. Individual variables end at different dates and contain data gaps. [NASA hourly OMNI](https://doi.org/10.48322/1shr-ht18) |
| `merged_interplanetary_disturbance_arrivals.csv` | UTC `time` is a disturbance arrival. The source and Richardson–Cane association columns distinguish cataloged ICME relations. The full merged table has 932 entries, including 497 associated with an ICME. `rc_icme_start/end` are ejecta boundaries, distinct from the arrival. [Richardson–Cane](https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm) and [NASA DONKI](https://kauai.ccmc.gsfc.nasa.gov/DONKI/) |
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
