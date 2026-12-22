# THE FIRELINE — Technical Documentation

**Event:** OOTY HACKS 2026 | THE SUMMIT EXPEDITION — MISSION 01: THE FIRELINE  
**Protocol:** DRAGO IN CHARGE (`DATA → INTELLIGENCE → ENGINEERING → VALIDATION → DEPLOYMENT`)  
**Domain:** Autonomous Wildfire Simulation & Containment Intelligence  
**Mode:** Offline-capable, deterministic, reproducible, modular Python platform

---

## 1. System Overview & Spatial/Temporal Contract

| Parameter | Value | Source |
| --- | --- | --- |
| Spatial grid | `64 × 64` cells (`4,096` cells) | `PS1_1.pdf` |
| Cell resolution | `100 m × 100 m` (`1.0 ha / cell`) | `PS1_1.pdf` |
| Domain extent | `6.4 km × 6.4 km` (`40.96 km²`) | Derived from `PS1_1.pdf` |
| Time step | `10 minutes` | `PS1_1.pdf` |
| Connectivity | Offline (no continuous internet required) | `PS1_1.pdf` |

---

## 2. Architecture & Module Responsibilities

```text
src/fireline/
├── core/          # GridSpec (64x64, 100m, 10min), RNGManager, security guards, domain types
├── io/            # Strict Pydantic config loader, JSON Schema validator, atomic RunManifest store
├── data/          # Schemas, synthetic messy scenario generator, preprocessing & feature pipeline
├── simulation/    # Physics-informed CA kernel (Moore 8-neighbor), state snapshots, headless runner
├── models/        # Leakage-safe features, DAID trainer/evaluator, predictor, native LightGBM/XGBoost adapters
├── routing/       # Generic MatrixCostMap and deterministic A* pathfinder (Manhattan/Octile/Chebyshev/Zero)
├── agents/        # Fleet specs (ENGINE, HOTSHOT, AIRTANKER), dynamic safety CostMaps, constraint coordinator
├── optimization/  # Gated Hungarian wrapper (SciPy), Greedy baseline, Constraint-aware ML+Hungarian+A* planner
├── evaluation/    # Paired multi-scenario, multi-seed evaluator exporting CSV/JSON/NPZ/manifest
├── cli/           # Offline CLI (`generate`, `train`, `evaluate`, `all`)
└── dashboard/     # Read-only + live-run offline Streamlit command interface
```

---

## 3. Data Engineering & Official Dataset Integration

- **Current data status:** Official OOTY HACKS 2026 datasets have not yet been provided. Every scenario generated under `data/synthetic/` is explicitly tagged `source_type = "synthetic"`.
- **Defects handled by `fireline.data.preprocessing`:**
  1. Duplicate weather records (deterministic sort + deduplication by `step_index`).
  2. Heterogeneous measurement units (`°F → °C`, `km/h → m/s`, `knots → m/s`).
  3. Sensor spikes / invalid outliers (documented physical bound clipping).
  4. Missing weather values (temporal linear interpolation + edge fill) and missing 2D grid cells (iterative 3×3 local neighbor average with global median fallback).
  5. Derived terrain & context features: slope magnitude, aspect (`np.gradient` scaled by `100 m`), local vegetation continuity (3×3 fuel mean), Euclidean distance to water & high-value assets.
- **Swapping in official datasets:** Use the JSON Schema contract in `schemas/scenario_mapping.json` to map official raster/CSV columns onto `raw_layers.npz`, `raw_weather.csv`, and `metadata.json` with `source_type = "official"`.

---

## 4. Physics-Informed Cellular Automata Methodology

Discrete cell states: `UNBURNED (0)`, `BURNING (1)`, `BURNED_OUT (2)`, `CONTAINED (3)`, `NON_BURNABLE (4)`.

For every burning neighbor $s$ adjacent to an unburned burnable target $d$ over $\Delta t = 10\text{ min}$:

$$
p_{s \to d} = \text{clip}\!\left(p_{\text{base}} \cdot f_{\text{fuel}} \cdot f_{\text{moist}} \cdot f_{\text{weather}} \cdot f_{\text{ret}} \cdot f_{\text{wind}}(s \to d) \cdot f_{\text{slope}}(s \to d) \cdot I_s \cdot f_{\text{dist}},\; 0,\; p_{\max}\right)
$$

- **Fuel factor:** $f_{\text{fuel}} = \text{clip}(F_d, 0, 1)^{\alpha}$
- **Moisture damping:** $f_{\text{moist}} = \exp(-k_m M_d)$ (rainfall wets fuel each step)
- **Wind coupling (Alexandridis-style):** $f_{\text{wind}} = \exp(c_1 v) \cdot \exp(c_2 v (\cos\theta_w - 1))$, where $\theta_w$ is the angle between wind **toward** vector and spread direction $s \to d$
- **Slope coupling:** $f_{\text{slope}} = \exp(k_s \cdot \text{clip}((E_d - E_s)/d_{sd}, -1, 1))$
- **Retardant suppression:** $f_{\text{ret}} = \exp(-k_r R_d)$ with linear decay per step
- **Combined ignition probability:** $P(\text{ignite } d) = 1 - \prod_{s \in N_8(d)} (1 - p_{s \to d})$
- **High-wind spotting:** optional bounded short-range ember jumps when wind exceeds `spotting_wind_threshold_mps`

All parameters live in `configs/default_config.yaml` and are validated by Pydantic (`CAParameters`).

---

## 5. Multi-Agent Coordination & Resource Optimization

### Limited Fleet (6 Units Across 2 Depots)
| Type | Count | Speed (cells/10 min) | Capacity | Refill Cooldown | Role & Constraints |
| --- | :---: | :---: | :---: | :---: | --- |
| `ENGINE` | 2 | 7 | 6 | 1 step | Direct attack + adjacent wetting; slope ≤ 0.48; roads faster; blocked by water/active fire |
| `HOTSHOT` | 2 | 5 | 8 | 1 step | Cuts persistent firelines / extinguishes; slope ≤ 0.72; blocked by water/active fire |
| `AIRTANKER` | 2 | 18 | 3 | 2 steps | Fast aerial knock-down + 3×3 retardant patch; ignores terrain/fire obstacles |

### Policies Compared (Paired Seeds, Identical Initial State)
1. **`no_intervention`** — Uncontrolled wildfire progression.
2. **`greedy_nearest`** — Uncoordinated nearest-burning-cell dispatch (no ML risk, no asset weights, no global matching).
3. **`hungarian_no_ml`** *(ablation)* — Global Hungarian assignment + A\* hazard-avoiding routing without ML frontier forecasting.
4. **`optimized_ml_hungarian`** — Priority scoring using ML ignition-risk map + asset priority + downwind head alignment + spatial diversification, solved via gated Hungarian assignment (`scipy.optimize.linear_sum_assignment`, max-cardinality partial matching) + A\* routing + proactive refill/cooldown.

---

## 6. Security & Threat Model

| Control | Implementation |
| --- | --- |
| Path traversal prevention | `resolve_safe_path()` blocks `..`, absolute escapes, and null bytes on all config/manifest/model paths. |
| Model deserialization safety | External ML adapters (`LightGBMNativeAdapter`, `XGBoostNativeAdapter`) strictly require native `.txt`/`.json`/`.ubj` files and reject `.pkl`/`.pickle`/`.joblib`/`.dill`/`.cloudpickle`. |
| Artifact integrity | Constant-time SHA-256 verification (`hmac.compare_digest`) before loading models or reading manifests. |
| Unsafe YAML / NPZ loading | `yaml.safe_load` and `np.load(..., allow_pickle=False)` enforced everywhere. |
| Offline & privacy boundary | Zero external network calls, zero telemetry (`.streamlit/config.toml` sets `gatherUsageStats = false`), no hardcoded secrets. |
| Local trusted model boundary | Self-trained local scikit-learn artifacts use `joblib` strictly within trusted local `models/local_sklearn/` gated by SHA-256 verification. Do **not** load untrusted third-party `.joblib`/`.pkl` files. |

---

## 7. Known Assumptions & Limitations

1. **Synthetic data limitation:** All current metrics and model scores were measured on synthetic landscapes generated from parameterized Gaussian/sinusoidal terrain and simulated weather. They validate software correctness, preprocessing, coordination, and reproducibility — **not** real-world forecast accuracy.
2. **CA physics approximation:** The Rothermel/Alexandridis-inspired discrete CA omits full 3D canopy fire, crown-transition spotting physics, radiant heat transfer, and smoke plume coupling. It is suitable for decision-support prototyping, not life-safety dispatch.
3. **Missing external ML packages:** `lightgbm` and `xgboost` are not installed in the current offline Python environment; local training uses `scikit-learn` (`HistGradientBoostingClassifier`, `RandomForestClassifier`, `LogisticRegression`), while native LightGBM/XGBoost adapters are ready for drop-in use.
4. **Static fleet & depot assumptions:** Default fleet counts, speeds, payloads, and cooldowns are configurable approximations pending official OOTY HACKS 2026 operational constraint sheets.
5. **Ground retreat edge case:** Ground units are blocked from entering active burning cells (`path[1:]`); if an active fire cell expands directly onto a parked ground unit between steps, the coordinator permits movement away onto safe terrain while prohibiting re-entry into burning cells.

---

## 8. Reproducible Offline Setup & Commands

```powershell
# 1. Run full unit & integration test suite (stdlib unittest; no pytest required)
$env:PYTHONPATH = "src"
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests/integration -v

# 2. Run end-to-end data generation -> DAID training -> paired evaluation
$env:PYTHONPATH = "src"
python -m fireline.cli.main --seeds "101,202,303" --max-steps 36 all

# 3. Launch the offline interactive dashboard
streamlit run app.py
```
