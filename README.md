# THE FIRELINE — Unified Wildfire Simulation & Containment Platform

**OOTY HACKS 2026 | THE SUMMIT EXPEDITION**  
Offline-capable, deterministic wildfire simulation, 6-model prediction, 3D Nilgiris terrain visualization, multi-agent containment optimization, and partial-observability resilience (`64 × 64` grid · `100 m` cells · `10-min` intervals).

> **Quick Links for Judges (Async Review)**  
> 🎬 **[Watch 3-Min AI-Narrated Live Demo (`docs/THE_FIRELINE_3min_Live_Demo.mp4`)](docs/THE_FIRELINE_3min_Live_Demo.mp4)** (`2:59`, `15.49 MB`, `1280×720`)  
> 📊 **[Open 14-Slide Presentation (`docs/THE_FIRELINE_Unified_Presentation_FINAL.pptx`)](docs/THE_FIRELINE_Unified_Presentation_FINAL.pptx)**  
> 📋 **[3-Min Reviewer Cheatsheet & Hard Q&A](docs/JUDGE_PITCH_CHEATSHEET.md)** · **[Architecture](docs/UNIFIED_ARCHITECTURE.md)** · **[BLACKOUT Final PDF](docs/blackout/DRAGO_FINAL_REPORT.pdf)**  
> 🧪 **Tests:** `51 / 51 pytest passing` · **Security:** Zero-pickle Bonus store, native LightGBM `.txt` / XGBoost `.json`, SHA-256 checks

---

## Visual Tour (Real App Screenshots)

| Unified Mission Control (`app.py`) | Core Replay (`canyon_updraft`: `710 → 203 → 14 ha`) |
| :---: | :---: |
| ![Unified Mission Control](docs/assets/overview.png) | ![Core Simulation Replay](docs/assets/core_replay_2d.jpg) |

| Real Nilgiris 3D Terrain (Doddabetta, Ooty) | Bonus `THE BLACKOUT` — `CAL01` Reconstruction |
| :---: | :---: |
| ![3D Doddabetta Terrain](docs/assets/core_3d_doddabetta.jpg) | ![BLACKOUT CAL01 Reconstruction](docs/assets/blackout_cal01.jpg) |

---

## Verified Headline Results

### Core Mission 01 — Full-Observability Benchmark (`120` runs: `8` sites × `3` seeds × `5` policies)

| Policy (`24` runs each) | Mean Burned (ha) | vs Greedy | Containment Time | Contain Rate | Protected Assets | Travel (km) | Violations |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_intervention` | `439.38` | — | `333.8 min` | `20.8%` | `67.13%` | `0.00` | `0` |
| `greedy_nearest` *(baseline)* | `44.00` | Baseline | `136.2 min` | `79.2%` | `93.07%` | `44.02` | `0` |
| `hungarian_no_ml` *(ablation)* | `10.33` | `-76.5%` | `91.7 min` | `95.8%` | `99.94%` | `20.04` | `0` |
| `rolling_horizon_mpc` *(2-step)* | `7.67` | `-82.6%` | `92.1 min` | `100.0%` | `99.78%` | `21.49` | `0` |
| **`optimized_ml_hungarian` ★** | **`7.54`** | **`-82.86%`** | **`89.6 min (-34.2%)`** | **`100.0%`** | **`100.00%`** | **`19.82 (-55.0%)`** | **`0`** |

- **50% Fleet Outage Stress (`reduced_fleet_50pct`):** `3.67 ha` (`100.0%` assets) vs `99.00 ha` greedy (`84.0%` assets) — **`-96.3%` burned area**, `0` violations.
- **6-Model DAID v2.0.0 (`30` physics-informed features, `8`-fold `GroupKFold` CV + untouched real Mudumalai holdout):**  
  `logistic_calibrated` ★ won real Mudumalai generalization (**`AUROC 0.7365`**, `AUPRC 0.4872`, `Brier 0.1711`, **`1.711 ms`** inference — `43×` faster than `lightgbm_native`), benchmarked directly against `random_forest` (`0.7331`), `lr_hgb_ensemble` (`0.7321`), native `lightgbm_native` `.txt` (`0.7261`), `hist_gradient_boosting` (`0.7078`), and native `xgboost_native` `.json` (`0.6999`).

### Bonus Mission 01 — `THE BLACKOUT` (Partial Observability, Exact `U1..U6` `resources.csv`)

| Policy (`9` runs each, `3` scenarios × `3` seeds) | Mean Burned (ha) | vs Greedy | Active End | Hard Violations |
| --- | :---: | :---: | :---: | :---: |
| `no_intervention` | `745.56` | — | `263.9` | `0` |
| `greedy_nearest` *(baseline)* | `257.78` | Baseline | `96.2` | `0` |
| `mean_risk_hungarian` | `64.89` | `-74.8%` | `0.0` | `0` |
| **`cvar_uncertainty_hungarian` ★** | **`64.78`** | **`-74.87%`** | **`0.0`** | **`0`** |

- **Adaptive-ESS 96-Particle SIR-PF (`CAL01`):** cured collapse (`min_ess 2.68 → 62.40`), Avg AUROC **`0.9380`**, Avg AUPRC `0.5575`, Avg Brier `0.04607`, Affected IoU `0.8529`.
- **Forensic Wind-Convention Catch:** `img_met` (`0.8471` IoU) vs `met_std` (`0.7100`) vs `xy_math` (`0.5673`) — **`+0.28` IoU gain**.
- **Unsupervised 3-Pillar Sensor Trust:** detects `DRONE_B` bias drift & partial blackouts automatically with zero hardcoded source IDs.
- **Blind Forecasts:** `40,960` coherent rows (`BLIND01` + `BLIND02`), `0` leakage violations, `0` coherence violations.

---

## Architecture (Zero Package Collisions)

```mermaid
flowchart LR
    A["Data & Provenance\n(Nilgiris DEM+ERA5 · PS1 zip · SHA-256)"] --> B["CausalPacketGate &\n3-Pillar Sensor Trust"]
    B --> C["Physics CA + 6-Model DAID\n(LogReg · HGB · RF · Ens · LGBM · XGB)"]
    C --> D["Dynamic CostMap + A* +\nHungarian / 2-Step MPC / CVaR"]
    D --> E["3-Page Streamlit Portal\n(2D + 3D pydeck + 30 Alerts)"]
```

- **`src/fireline/`** — Core simulation, data cleaner, real Nilgiris DEM/ERA5 cache, 6-model DAID v2, A*, Hungarian, 2-step `RollingHorizonMPCPlanner`, offline `pydeck` 3D view (`map_provider=None`, `map_style=None`).
- **`src/fireline_blackout/`** — Official `PS1` `THE BLACKOUT` pipeline, `CausalPacketGate`, unsupervised trust engine, Adaptive-ESS SIR-PF, LOCO Platt honesty gate, exact `U1..U6` CVaR containment, zero-pickle JSON/NPZ model store.
- **Adaption Labs Audit (`data/adaption_exports/`):** stripped `19,964 / 19,999` (`99.82%`) off-domain filler rows from a `152.6 MB` AutoScientist export down to `30/30` numerically verified alerts (`en`, `ta`, `ml`, `te`, `hi`; Kannada `kn` missing; `human_review_required = true`).

---

## Quick Start & Reproduction (Offline)

```powershell
# 1. Install dependencies (Python 3.11 recommended)
python -m pip install -r requirements.txt

# 2. Launch the unified 3-page Streamlit command portal
python -m streamlit run app.py

# 3. Run the complete test suite (51/51 passing)
$env:PYTHONPATH = "src"
python -m pytest -v

# 4. Inspect unified artifact status or re-run pipelines
python -m fireline.cli.unified status
python -m fireline.cli.unified run-core
python -m fireline.cli.unified run-blackout
```

---

## Key Submission Files & Data Provenance

| Artifact | Path | Notes |
| --- | --- | --- |
| Live Demo Video (`2:59`) | `docs/THE_FIRELINE_3min_Live_Demo.mp4` | `1280×720` H.264/AAC, AI-narrated walkthrough |
| Presentation Deck (`14` slides) | `docs/THE_FIRELINE_Unified_Presentation_FINAL.pptx` | Live repo charts & tables |
| Blind Forecast Submissions | `runs/blind_submissions/PS1_BLIND_ALL_FORECASTS.csv` | `40,960` rows (`BLIND01_forecasts.csv` + `BLIND02_forecasts.csv`) |
| Integrity Digests & Audit | `runs/blind_submissions/submission_hashes.json` | Paired with `causal_leakage_audit.json` |
| Native Core Tree Models | `models/local_daid/` | `lightgbm_fireline.txt`, `xgboost_fireline.json`, `model_card.json` |
| Audited Multilingual Alerts | `data/adaption_exports/verified_multilingual_alerts.json` | `30/30` numeric audit PASS |
| Technical & PDF Reports | `docs/DRAGO_BENCHMARK_REPORT.md` · `docs/blackout/` | `DRAGO_FINAL_REPORT.pdf`, `DRAGO_BLUEPRINT.pdf`, threat model |

**Honest Data Provenance & Limitations:**  
- **Real data:** Mudumalai (`871–1,182 m`, `2024-03-11`) & Doddabetta (`1,944–2,595 m`, `2024-03-15`) use cached **Copernicus DEM GLO-90** (ESA DOI `10.5270/ESA-c5d3d65`) and **Open-Meteo ERA5** historical weather (CC BY 4.0); fuel, moisture, and assets are labeled terrain-derived proxies.
- **Synthetic benchmarks:** `6` Core counterfactual scenarios and the official `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` (`10/10` SHA-256 matched) validate algorithms — **decision-support prototype only**, not certified for live emergency dispatch.
- **Known gaps:** discrete CA (no 3D crown/smoke transfer), Kannada (`kn`) missing from AutoScientist output, and the `35B` LoRA adapter requires ~`20+ GB` VRAM (kept cloud-only, won't fit on a `6 GB` RTX 3050).
