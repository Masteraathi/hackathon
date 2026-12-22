# THE FIRELINE — 3-Minute Async Reviewer & Hard Q&A Cheatsheet

> Synced to verified repo outputs (`runs/latest_eval/`, `models/local_daid/`, `runs/evaluation/`, `runs/containment/`, `51/51` `pytest` passing).

## The 3-Minute Walkthrough (`docs/THE_FIRELINE_3min_Live_Demo.mp4`)

### 0:00 – 0:34 · Mission Control (`app.py`)
- Unified offline wildfire simulation, prediction, and containment platform covering **both** Core Mission 01 and the 12th-Hour Bonus Mission **THE BLACKOUT** on a `64 × 64` × `100 m` × `10-min` grid.
- Headline KPIs: **`-82.86%` Core burned area** (`7.54` vs `44.00 ha`, `120` runs), **`-74.87%` Bonus burned area** (`64.78` vs `257.78 ha`, `9` runs), **`0` hard constraint violations**, **Causal leak gate `PASS`**.

### 0:34 – 1:48 · Core Mission — Replay, 3D Terrain & 6 Models
- **Simulation replay (`canyon_updraft`):** `710 ha` (`no_intervention`) → `203 ha` (`greedy_nearest`) → **`14 ha`** (`optimized_ml_hungarian`, contained by `t=100 min`).
- **3D Nilgiris terrain (`nilgiris_doddabetta_real`):** cached Copernicus DEM GLO-90 + ERA5 historical weather near Ooty rendered via `pydeck` WebGL (`map_provider=None`, `map_style=None`, no API keys).
- **120-run benchmark & stress tests:** `optimized_ml_hungarian` achieves `100.0%` containment, `100.00%` protected assets, `-34.21%` time, `-54.98%` travel, and **`-96.3%` burned area** (`3.67` vs `99.00 ha`, `100.0%` vs `84.0%` assets) under `50%` fleet outage (`reduced_fleet_50pct`). Also benchmarks 2-step `rolling_horizon_mpc` (`7.67 ha`, `100.0%` contained).
- **6-model DAID v2.0.0 (`30` features):** benchmarks `logistic_calibrated`, `lr_hgb_ensemble`, `hist_gradient_boosting`, `random_forest`, native **`lightgbm_native` (`.txt`)**, and native **`xgboost_native` (`.json`)**. On unseen real Mudumalai holdout, `logistic_calibrated` wins (`AUROC 0.7365`, `AUPRC 0.4872`, `1.711 ms` — `43×` faster than LightGBM `74.321 ms`).

### 1:48 – 2:59 · Bonus Mission (`THE BLACKOUT`) & Rigor
- **`img_met` wind-convention catch:** `0.5673` (`xy_math`) → `0.7100` (`met_std`) → **`0.8471` IoU** (`+0.28` gain).
- **Online 3-pillar sensor trust engine:** catches `DRONE_B` bias drift & partial blackouts with zero hardcoded source IDs.
- **Adaptive-ESS 96-particle SIR-PF:** cures collapse (`min_ess 2.68 → 62.40`), reaching `0.9380` Avg AUROC / `0.04607` Avg Brier on `CAL01`.
- **Exact `U1..U6` `cvar_uncertainty_hungarian`:** `257.78 → 64.78 ha` (`-74.87%` vs greedy, `-91.31%` vs `no_intervention`, `0.0` active end, `0` hard violations).
- **Engineering & alerts:** `51/51` `pytest` tests passing, strict zero-pickle bonus store, `40,960` coherent blind forecast rows, SHA-256 manifests, and `30/30` numerically audited multilingual alerts (`en`, `ta`, `ml`, `te`, `hi`) after filtering `99.82%` off-domain filler.

---

## Top 10 Hard Judge Questions & Exact Honest Answers

1. **Is this real data or synthetic?**
   - Bonus `THE BLACKOUT` uses the official `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` (synthetic benchmark, `10/10` SHA-256 verified). Core combines **real cached Copernicus DEM GLO-90 elevation + Open-Meteo ERA5 historical weather** for Mudumalai (`871–1,182 m`) & Doddabetta (`1,944–2,595 m`) with explicit terrain-derived fuel/moisture/asset proxies, plus `6` synthetic counterfactual scenarios.
2. **How do you guarantee zero data leakage?**
   - Core uses disjoint scenario-grouped 8-fold `GroupKFold` CV + untouched real holdout (`nilgiris_mudumalai_real`). Bonus uses `CausalPacketGate` enforcing `available_step <= cutoff_step`, SHA-256 digests, and negative unit tests raising `LeakageViolationError`.
3. **Why did `logistic_calibrated` beat LightGBM / XGBoost?**
   - Under DRAGO discipline we benchmark simple vs complex models honestly. On unseen real Mudumalai holdout, our `30` directional physics-interaction features with calibrated logistic regression scored `0.7365` AUROC (`1.71 ms`) vs `random_forest` (`0.7331`, `97.2 ms`), `lr_hgb_ensemble` (`0.7321`, `22.5 ms`), `lightgbm_native` (`0.7261`, `74.3 ms`), `hist_gradient_boosting` (`0.7078`, `21.2 ms`), and `xgboost_native` (`0.6999`, `46.2 ms`). Native non-pickle `.txt`/`.json` LightGBM and XGBoost models are shipped alongside it.
4. **Did you catch any real bugs during verification?**
   - Yes, four: (1) ground units routing onto burning road cells (`15–21 → 0` violations), (2) 4,096-cell SIR particle collapse (`min_ess 2.68 → 62.40`), (3) `img_met` wind-convention mismatch (`+0.28` IoU), and (4) `99.82%` off-domain filler (`19,964/19,999` rows) inside an Adaption Labs export.
5. **How does it handle sudden wind shifts or half the fleet failing?**
   - Tested across `reduced_fleet_50pct` (`3.67` vs `99.00 ha`, `-96.3%`, `100.0%` vs `84.0%` assets), `sudden_wind_shift_gust`, `noisy_weather_sensors`, and `70%` blackout (`50.5` vs `112.5 ha` greedy) — `0` hard violations throughout.
6. **How does the 3D terrain view work offline?**
   - `pydeck` `ColumnLayer` configured with `map_provider=None` and `map_style=None` — local WebGL extrusion from cached DEM elevations, no API keys required.
7. **Is this safe to deploy in a real wildfire today?**
   - No — it is a verified decision-support prototype on discrete CA + benchmark data. Real dispatch requires live agency feeds, 3D crown/smoke physics, human-reviewed alerts, and certified field validation.
8. **Why isn't the `35B` Adaption Labs LoRA running live?**
   - It requires ~`20+ GB` memory and won't fit on a `6 GB` RTX 3050 laptop GPU offline; we audited and kept only the `30` numerically verified multilingual alerts (`human_review_required = true`). Next step is a local `3B–4B` adapter on clean wildfire-only DAID v2 data.
9. **Can someone tamper with your model or dataset files?**
   - Every manifest and model artifact undergoes constant-time SHA-256 verification before loading; path-traversal guards block `..` escapes; Bonus uses strict zero-pickle JSON/NPZ; Core ships native LightGBM `.txt` & XGBoost `.json`; `yaml.safe_load` and `allow_pickle=False` are enforced throughout.
10. **What's next after the hackathon?**
    - NASA FIRMS live active-fire CSV ingestion through `CausalPacketGate`, native-speaker verified Kannada (`kn`) + regional alerts, real ESA WorldCover fuel/asset rasters, and stochastic multi-step MILP/MPC across ensemble wind shifts.
