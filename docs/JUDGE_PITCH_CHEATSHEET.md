# THE FIRELINE — 3-Minute Judge Pitch & Hard Q&A Cheatsheet

## The 3-Minute Live Demo Script (Hit 3 Unforgettable Moments)

### 0:00 – 0:40 · Mission Control (`app.py`)
- "We built **THE FIRELINE**, an offline wildfire simulation, prediction, and containment platform covering **both** Core Mission 01 and the 12th-Hour Bonus Mission **THE BLACKOUT** on a `64 × 64` × `100 m` × `10-min` grid."
- Point to the live KPI cards: **`-85.1%` Core burned area**, **`-74.9%` Bonus burned area**, **`0` hard constraint violations**, **Causal leak gate `PASS`**.

### 0:40 – 1:45 · Core Mission — 3D Terrain, Bayes Ceiling & Optimization
- Switch to **Core — THE FIRELINE** → pick `nilgiris_mudumalai_real` (or `canyon_updraft`) → toggle **`3D terrain (offline)`** (zero internet map tiles, real Copernicus DEM GLO-90 elevation!).
- Drag the 10-min slider comparing `no_intervention` vs `greedy_nearest` vs `optimized_ml_hungarian` vs `rolling_horizon_mpc`.
- Click **DAID models & calibration**: show how our `30` physics-informed features reach the **exact stochastic Bayes ceiling** (`AUROC 0.8370` vs `0.8369`, `Brier 0.1328` vs `0.1326`) — and compare **native LightGBM `.txt` / XGBoost `.json`** models!

### 1:45 – 2:40 · Bonus Mission — `THE BLACKOUT` Forensics
- Switch to **Bonus — THE BLACKOUT**:
  1. Show the **`img_met` wind-convention catch** (`0.567 → 0.847` IoU — +0.28 gain from verifying grid physics!).
  2. Show the **online 3-pillar sensor trust timeline** (`DRONE_B` dropping automatically during bias drift with zero hardcoded source IDs!).
  3. Show **Adaptive-ESS Particle Filter** curing particle collapse (`min_ess 2.68 → 62.40`, `0.9380` Avg AUROC) and **`U1..U6` `cvar_uncertainty_hungarian`** containment (`257.8 → 64.8 ha`, `0` violations).

### 2:40 – 3:00 · Rigor & Bonus Wrap (15 Seconds)
- Mention: "`49+` automated tests passing, strict zero-pickle bonus boundary, `40,960` coherent blind forecast rows, SHA-256 manifests, and 30 numerically audited multilingual alerts (`en`, `ta`, `ml`, `te`, `hi`) after we filtered out `99.82%` off-domain filler from an Adaption Labs export."

---

## Top 10 Hard Judge Questions & Exact Honest Answers

1. **Is this real data or synthetic?**
   - Bonus `THE BLACKOUT` uses the official `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` (synthetic benchmark, `10/10` SHA-256 verified). Core combines **real cached Copernicus DEM GLO-90 elevation + Open-Meteo ERA5 historical weather** for Mudumalai & Doddabetta (Nilgiris) with explicit terrain-derived fuel/asset proxies, plus 6 synthetic counterfactual scenarios.
2. **How do you guarantee zero data leakage?**
   - Core uses disjoint scenario-grouped `GroupKFold` CV + untouched holdout. Bonus uses `CausalPacketGate` enforcing `available_step <= cutoff_step`, SHA-256 digests, and negative unit tests raising `LeakageViolationError`.
3. **Why did you test `logistic_calibrated` alongside LightGBM / XGBoost?**
   - Under DRAGO discipline we compare simple vs complex models honestly. Our `30` directional physics-interaction features match the exact stochastic Bayes ceiling on Core while inferring in `<1 ms` with top calibration; native non-pickle `.txt`/`.json` LightGBM and XGBoost models are benchmarked side-by-side.
4. **Did you catch any real bugs during verification?**
   - Yes, three: (1) ground units routing onto burning road cells (`15–21 → 0` violations), (2) 4,096-cell SIR particle collapse (`min_ess 2.68 → 62.40`), and (3) `99.82%` off-domain filler inside the returned Adaption Labs dataset.
5. **How does it handle sudden wind shifts or half the fleet failing?**
   - Stress tests cover +90° wind shifts, 50% fleet outage, noisy weather sensors, and 70% blackout — zero hard violations, holding `~99.7%` assets at half fleet vs `73.6%` greedy.
6. **How does the 3D terrain view work offline?**
   - `pydeck` `ColumnLayer` with `map_style=None` — pure local WebGL extrusion using cached DEM elevations, zero external map tiles or API keys.
7. **Is this safe to deploy in a real wildfire today?**
   - No — it is a verified decision-support prototype on discrete CA + benchmark data. Real dispatch requires live agency feeds, 3D crown/smoke physics, human-reviewed alerts, and certified field validation.
8. **Why isn't the `35B` Adaption Labs LoRA running live?**
   - It requires ~`20+ GB` memory and won't fit on a `6 GB` RTX 3050 laptop GPU offline; we audited and kept only the `30` numerically verified multilingual alerts (`human_review_required = true`). Next step is a local `3B–4B` adapter on clean wildfire-only data.
9. **Can someone tamper with your model or dataset files?**
   - Every manifest and model artifact undergoes constant-time SHA-256 verification before loading; path-traversal guards block `..` escapes; Bonus uses strict zero-pickle JSON/NPZ; `yaml.safe_load` and `allow_pickle=False` are enforced throughout.
10. **What's next after the hackathon?**
    - NASA FIRMS live active-fire CSV ingestion through `CausalPacketGate`, native-speaker verified Kannada (`kn`) + regional alerts, real vegetation/fuel survey rasters, and multi-step MILP/MPC across uncertain weather ensembles.
