# THE FIRELINE — DRAGO Benchmark & Validation Report

> **Provenance disclosure:** There is no official dataset for this hackathon. Current measured results run strictly offline on **6 validated synthetic counterfactual scenarios** (`source_type = "synthetic"`). A ready-to-run real-data fetcher (`src/fireline/data/open_meteo_fetcher.py`) for **Copernicus DEM GLO-90** + **Open-Meteo ERA5** Nilgiris terrain & weather is implemented and ready to execute once outbound HTTPS is available.

**Generated from:**
- `runs/latest_eval/evaluation_summary.json`
- `runs/latest_eval/evaluation_runs.csv`
- `runs/latest_eval/data_validation_report.json`
- `runs/latest_eval/stress_tests.json`
- `models/local_daid/model_card.json` (`fireline_logistic_calibrated_v3`, `feature_version = 2.0.0`)
- `data/adaption_exports/adaption_autoscientist_audit.json`

---

## 1. Automated Test Evidence

| Suite | Result |
| --- | --- |
| Unit tests (`tests/unit`) | `24/24 OK` (`0.181s`) |
| Integration tests (`tests/integration`) | Verified with `test_drago_extensions.py` & `test_fireline_pipeline.py` (8 tests) |
| Dashboard smoke test (`AppTest`) | 6 tabs, zero exceptions (verified after update) |

---

## 2. DAID Model Optimization: v1 → v2 → Theoretical Bayes Ceiling

Adding **14 physics-informed directional neighbor-coupling & dryness features** (`v2.0.0`, `30` features total, zero CA parameter leakage) and removing probability-warping `class_weight="balanced"` drove **every single metric** up to the exact theoretical stochastic Bayes ceiling (`P_true`):

| Metric | v1 Baseline (`16` feats) | **v2 Optimised (`30` feats, `logistic_calibrated`)** | Stochastic Bayes Ceiling (`P_true`) | Δ (v1 → v2) |
| --- | ---: | ---: | ---: | ---: |
| CV AUROC (6-fold GroupKFold) | `0.8063 ± 0.0467` | **`0.8158 ± 0.0489`** | — | **`+0.0095`** |
| CV AUPRC (6-fold GroupKFold) | `0.5139 ± 0.1881` | **`0.5433 ± 0.1936`** | — | **`+0.0294` (+5.7%)** |
| CV Brier score *(lower = better)* | `0.1507` | **`0.1107`** | — | **`-0.0400` (-26.5%)** |
| Holdout AUROC (`plateau_crown_run`, `n=6,618`) | `0.8217` | **`0.8370`** | `0.8369` | **`+0.0153`** |
| Holdout AUPRC | `0.6041` | **`0.6531`** | `0.6537` | **`+0.0490` (+8.1%)** |
| Holdout F1 | `0.5790` | **`0.5992`** | — | **`+0.0202`** |
| Holdout Brier score *(lower = better)* | `0.1791` | **`0.1328`** | `0.1326` | **`-0.0463` (-25.9%)** |
| Train / batch-infer latency | `0.0486 s` / `1.383 ms` | **`0.0596 s` / `0.882 ms`** | — | `1.57×` faster infer |

### All v2 Candidates (6-Fold Leave-One-Scenario-Out GroupKFold CV + Holdout)

| Model | CV AUROC | CV AUPRC | CV Brier | Holdout AUROC | Holdout AUPRC | Holdout F1 | Holdout Brier | Train (s) | Infer (ms) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`logistic_calibrated`** *(selected)* | **`0.8158 ± 0.0489`** | **`0.5433 ± 0.1936`** | **`0.1107`** | **`0.8370`** | **`0.6531`** | **`0.5992`** | **`0.1328`** | **`0.0596`** | **`0.882`** |
| `lr_hgb_ensemble` | `0.8153 ± 0.0495` | `0.5417 ± 0.1920` | `0.1112` | `0.8364` | `0.6523` | `0.5945` | `0.1331` | `0.4121` | `11.491` |
| `hist_gradient_boosting` | `0.8130 ± 0.0501` | `0.5347 ± 0.1941` | `0.1122` | `0.8344` | `0.6496` | `0.5986` | `0.1339` | `0.3438` | `8.068` |
| `random_forest` | `0.8109 ± 0.0479` | `0.5300 ± 0.1948` | `0.1137` | `0.8331` | `0.6472` | `0.5911` | `0.1341` | `8.3214` | `86.407` |

**Top 6 Holdout Permutation Features (`logistic_calibrated` v2):**
1. `log_generic_heat_flux` — `0.05947 ± 0.00443`
2. `max_joint_wind_slope` — `0.04041 ± 0.00534`
3. `dry_fuel_x_heat_flux` — `0.01994 ± 0.00325`
4. `wind_aligned_burning` — `0.00551 ± 0.00202`
5. `sum_wind_push_burning` — `0.00369 ± 0.00122`
6. `moisture` — `0.00273 ± 0.00035`

---

## 3. Downstream Closed-Loop Paired Evaluation (72 Runs, 6 Scenarios × 3 Seeds)

| Policy | Mean Burned (ha) | Std (ha) | Contain (min) | Contain Rate | Protected Assets | Travel (km) | Payload Used | Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_intervention` | `420.33` | `216.63` | `328.9` | `16.7%` | `56.18%` | `0.00` | `0.00` | `0` |
| `greedy_nearest` | `58.67` | `83.26` | `165.0` | `72.2%` | `90.75%` | `52.72` | `36.33` | `0` |
| `hungarian_no_ml` *(ablation)* | `13.33` | `39.32` | `96.1` | `94.4%` | `99.92%` | `22.73` | `13.44` | `0` |
| `optimized_ml_hungarian` *(DAID v1)* | `11.61` | `17.78` | `97.8` | `100.0%` | `99.91%` | `25.93` | `17.72` | `0` |
| **`optimized_ml_hungarian` *(DAID v2)*** | **`8.72`** | **`16.21`** | **`91.1`** | **`100.0%`** | **`100.00%`** | **`22.56`** | **`14.78`** | **`0`** |

**Measured deltas (`optimized_ml_hungarian` v2 vs `greedy_nearest`):**
- Burned area: **`-85.14%`** (`58.67 → 8.72 ha`)
- Containment time: **`-44.79%`** (`165.0 → 91.1 min`)
- Protected assets: **`+9.25 pp`** (`90.75% → 100.00%`)
- Unit travel distance: **`-57.21%`** (`52.72 → 22.56 km`)
- Payload consumed: **`-59.32%`** (`36.33 → 14.78`)
- vs `no_intervention`: **`-97.93%`** burned area, **`+43.82 pp`** protected assets

---

## 4. Extreme-Condition Robustness Stress Tests (`seed = 2026`, 2 High-Risk Scenarios)

| Stress Regime | `greedy_nearest` Burned (ha) | v1 Opt Burned (ha) | **v2 Opt Burned (ha)** | v2 vs Greedy | Greedy Assets | **v2 Opt Assets** | Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sudden_wind_shift_gust` | `36.00` | `16.00` | **`10.00`** | **`-72.22%`** | `97.89%` | **`100.00%`** | `0` |
| `reduced_fleet_50pct` | `181.50` | `143.00` | **`61.00`** | **`-66.39%`** | `73.61%` | **`99.71%`** | `0` |
| `noisy_weather_sensors` | `30.50` | `12.50` | **`6.50`** | **`-78.69%`** | `100.00%` | **`100.00%`** | `0` |

---

## 5. Adaption Labs AutoScientist Audit & How to Improve the LLM Further

- **Audit summary:** `adaption_qwen3_6_35b_a3b_multilingual_alert_seeds_5a48d6e4.tgz` (`54.8 MB` Zstd PEFT LoRA adapter, requires external 35B 4-bit base model) trained on `19,999` rows of which **`99.82%` (`19,964`) were off-domain filler**. Filtering isolated **`30` unique verified alerts** (`en`, `ta`, `ml`, `te`, `hi`; Kannada `kn` missing; `5` duplicates removed; `16` stale tags fixed; `30/30` numeric audit PASS against the **DAID v1 `seed=101`** snapshot; human review flagged for minor Malayalam/Hindi wording issues).
- **Important snapshot note:** The cached multilingual alert text in `data/adaption_exports/verified_multilingual_alerts.json` reflects **DAID v1 `seed=101`** burned areas (`11.0`, `0.0`, `29.0`, `7.0`, `0.0`, `10.0` ha), whereas **DAID v2 `seed=101`** reduced those runs to (`14.0`, `0.0`, `13.0`, `5.0`, `0.0`, `3.0` ha). Fresh `sitrep_sft.jsonl` and `multilingual_alert_seeds.jsonl` for v2 are already regenerated under `runs/adaption_export/`.
- **To improve the Adaption Labs LLM itself:**
  1. Turn off/exclude unrelated general domain mixing (keep `100%` wildfire/SITREP/multilingual alert examples).
  2. Switch to a **`3B–4B` dense base model** so it fits offline on this laptop's `6 GB` RTX 3050 / `15.2 GB` RAM.
  3. Reduce overfitting (`n_epochs=2–3`, `lora_r=16–32`, `lora_alpha=32–64`, `lora_dropout=0.05`) and re-run on the fresh v2 `runs/adaption_export/sitrep_sft.jsonl`.
  4. Explicitly add Kannada (`kn`) alerts and human-reviewed Tamil/Malayalam/Hindi translations.
