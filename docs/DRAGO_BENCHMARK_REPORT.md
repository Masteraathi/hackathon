# THE FIRELINE — DRAGO Benchmark & Validation Report (Final Unified Edition)

> **Data provenance disclosure:**
> - **Bonus Mission (`THE BLACKOUT`):** Official `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` (synthetic benchmark, `10/10` SHA-256 verified match).
> - **Core Mission (`THE FIRELINE`):** **2 real hybrid Nilgiris sites** cached offline via **Copernicus DEM GLO-90** (`16×16` lattice bilinearly interpolated to `64×64`, ESA DOI `10.5270/ESA-c5d3d65`) + **Open-Meteo ERA5** historical weather (`2024-03-11` Mudumalai, `2024-03-15` Doddabetta, CC BY 4.0, with explicit terrain-derived fuel/asset proxies) **plus 6 synthetic counterfactual scenarios**.

---

## 1. Full 6-Model DAID v2.0.0 Comparison (`30` Features, Incl. Native LightGBM & XGBoost)

- **CV protocol:** **8-fold leave-one-scenario-out `GroupKFold`** across all 8 scenarios (6 synthetic + 2 real Nilgiris sites, zero spatial/temporal leakage).
- **Unseen real-region holdout:** `nilgiris_mudumalai_real` (coping with real March 2024 ERA5 wind/humidity shift!).
- **Native non-pickle exports verified in `models/local_daid/`:** `lightgbm_fireline.txt` (`e7210e29…`) & `xgboost_fireline.json` (`e52c118c…`).

| Model | Framework | 8-Fold CV AUROC | CV AUPRC | CV Brier | Real Nilgiris AUROC | Real Nilgiris AUPRC | Real F1 | Real Brier | Train (s) | Infer (ms) |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`logistic_calibrated`** *(selected)* | `scikit-learn` | `0.7962 ± 0.0542` | **`0.4937`** | **`0.1117`** | **`0.7365`** | **`0.4872`** | `0.4476` | `0.1711` | **`0.0526`** | **`1.711`** |
| `lr_hgb_ensemble` | `scikit-learn` | **`0.7965 ± 0.0533`** | `0.4908` | **`0.1117`** | `0.7321` | `0.4738` | `0.4784` | `0.1704` | `0.3857` | `22.450` |
| `hist_gradient_boosting` | `scikit-learn` | `0.7942 ± 0.0536` | `0.4802` | `0.1128` | `0.7078` | `0.4273` | `0.4396` | `0.1747` | `0.3629` | `21.225` |
| `random_forest` | `scikit-learn` | `0.7918 ± 0.0537` | `0.4848` | `0.1154` | `0.7331` | `0.4741` | **`0.5095`** | **`0.1690`** | `10.6058` | `97.184` |
| `xgboost_native` | `xgboost` | `0.7915 ± 0.0544` | `0.4899` | `0.1139` | `0.6999` | `0.4095` | `0.3809` | `0.1808` | `1.5863` | `46.218` |
| `lightgbm_native` | `lightgbm` | `0.7805 ± 0.0753` | `0.4809` | `0.1141` | `0.7261` | `0.4607` | `0.4833` | `0.1714` | `0.8795` | `74.321` |

*Key scientific finding:* Simple calibrated linear model with `30` physics-informed directional features outperformed both LightGBM and XGBoost on out-of-distribution **real Mudumalai terrain + ERA5 weather** (`+0.0104` to `+0.0366` AUROC) at **`27×–43×` faster inference**. *(Previously on the 6-synthetic-only `plateau_crown_run` holdout, v2 matched the exact stochastic Bayes ceiling: `AUROC 0.8370` vs `0.8369`, `AUPRC 0.6531` vs `0.6537`, `Brier 0.1328` vs `0.1326`.)*

---

## 2. Core Closed-Loop Evaluation (`120` Runs: 8 Scenarios × 3 Seeds × 5 Policies)

| Policy | Runs | Mean Burned (ha) | Contain (min) | Contain Rate | Protected Assets | Travel (km) | Payload | Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_intervention` | 24 | `439.38` | `333.8` | `20.8%` | `67.13%` | `0.00` | `0.00` | `0` |
| `greedy_nearest` | 24 | `44.00` | `136.2` | `79.2%` | `93.07%` | `44.02` | `30.08` | `0` |
| `hungarian_no_ml` *(ablation)* | 24 | `10.33` | `91.7` | `95.8%` | `99.94%` | `20.04` | `12.42` | `0` |
| **`optimized_ml_hungarian`** *(winner)* | 24 | **`7.54`** | **`89.6`** | **`100.0%`** | **`100.00%`** | **`19.82`** | **`13.25`** | **`0`** |
| `rolling_horizon_mpc` *(2-step lookahead)* | 24 | `7.67` | `92.1` | **`100.0%`** | `99.78%` | `21.49` | `14.12` | `0` |

**Measured deltas (`optimized_ml_hungarian` vs `greedy_nearest`):**
- Burned area: **`-82.86%`** (`44.00 → 7.54 ha`)
- Containment time: **`-34.21%`** (`136.2 → 89.6 min`)
- Protected assets: **`+6.93 pp`** (`93.07% → 100.00%`)
- Unit travel distance: **`-54.98%`** (`44.02 → 19.82 km`)
- Payload consumed: **`-55.95%`** (`30.08 → 13.25`)

*Honest ablation:* 2-step `rolling_horizon_mpc` matched `optimized_ml_hungarian` under 50% fleet outage (`3.67 ha`, `100.0%` assets) and `100.0%` containment rate, while single-step calibrated Hungarian edged it slightly on mean burn (`7.54` vs `7.67 ha`) and travel (`19.82` vs `21.49 km`) because calibrated `t+1` probabilities already capture the near-term risk wavefront.

---

## 3. Extreme-Condition Stress Tests (`nilgiris_mudumalai_real`, `nilgiris_doddabetta_real`, `plateau_crown_run`)

| Stress Regime | Greedy Burned | Opt Burned | MPC Burned | Greedy Assets | Opt Assets | MPC Assets | Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reduced_fleet_50pct` (3 units) | `99.00 ha` | **`3.67 ha` (`-96.3%`)** | **`3.67 ha` (`-96.3%`)** | `84.00%` | **`100.00%`** | **`100.00%`** | `0` |
| `sudden_wind_shift_gust` (+90° / +4.5 m/s) | `0.00 ha` | `1.00 ha` | `2.67 ha` | `100.00%` | `100.00%` | `100.00%` | `0` |
| `noisy_weather_sensors` | `0.00 ha` | `1.33 ha` | `3.33 ha` | `100.00%` | `100.00%` | `100.00%` | `0` |

*(Note: Calm March 2024 morning winds in both Nilgiris sites kept baseline spread low, making `greedy_nearest` average `0.00 ha` on the 2 weather stress runs while `reduced_fleet_50pct` exposed the huge `-96.3%` gap on `plateau_crown_run`.)*

---

## 4. Bonus Mission (`THE BLACKOUT`) & Adaption Labs Summary

- Full Bonus `THE BLACKOUT` evidence: [docs/blackout/DRAGO_FINAL_REPORT.pdf](blackout/DRAGO_FINAL_REPORT.pdf) (`0.9380` Avg AUROC, `0.5575` Avg AUPRC, `0.8529` Affected IoU, `64.78` vs `257.78 ha` greedy `-74.87%`, `40,960` coherent blind rows, `0` hard violations).
- Adaption Labs audit (`data/adaption_exports/adaption_autoscientist_audit.json`): `152.6 MB` (`99.82%` off-domain filler) → `30` verified alerts (`en`, `ta`, `ml`, `te`, `hi`, `30/30` numeric pass, human review required, `kn` missing).
- Interactive offline **3D `pydeck` terrain + fire view** (`map_style=None`, zero external map tiles) added to Core Tab 1, projecting real WGS84 coordinates for both Nilgiris sites.
- Local clutter cleaned (`models/local_sklearn/`, `runs/fireline_adaption_bundle*` removed; `specialquest/` backup untouched).
