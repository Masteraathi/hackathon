# THE FIRELINE

**OOTY HACKS 2026 | THE SUMMIT EXPEDITION — MISSION 01: Autonomous Wildfire Simulation & Containment Intelligence**

Offline-capable, deterministic, reproducible Python platform combining:
- **Multi-source Data Cleaning & Real-Data Fetcher** (handles duplicates, missing values, spikes, mixed `°F`/`km/h`/`knots` units; ready-to-run **Copernicus DEM GLO-90 + Open-Meteo ERA5** fetcher for Mudumalai & Doddabetta, Nilgiris)
- **Physics-Informed Cellular Automata Engine** (`64 × 64` grid, `100 m` cells, `10-min` intervals, wind/slope/fuel/moisture/rain/retardant coupling)
- **DAID Predictive Intelligence** (leave-one-scenario-out `GroupKFold` CV, probability calibration, untouched holdout evaluation, and native non-pickle LightGBM `.txt` / XGBoost `.json` support)
- **Multi-Agent Coordination & Optimization** (`ENGINE`, `HOTSHOT`, `AIRTANKER` safety-enforced coordinator; `greedy_nearest` vs `hungarian_no_ml` vs `optimized_ml_hungarian` using ML risk + gated Hungarian assignment + A\* routing)
- **Extreme-Condition Stress Testing** (sudden 90° wind shift + gust, 50% fleet outage, noisy weather sensors — `0` hard constraint violations)
- **Adaption Labs Offline Exporter** (`sitrep_sft.jsonl`, `multilingual_alert_seeds.jsonl`, `adaption_blueprint_policy.json` under `runs/adaption_export/`)
- **Interactive Offline Streamlit Command Dashboard** (5 tabs: Simulation replay, Baseline/ablation/stress tests, DAID models & calibration, Data audit & Adaption export, Live local runner)

> **Data Notice:** No official dataset is provided for this hackathon. Current cached runs use **6 validated synthetic counterfactual scenarios** (`source_type = "synthetic"`). Run `fetch-real` on an internet-connected shell to also cache real **Copernicus DEM GLO-90 + Open-Meteo ERA5** Nilgiris data locally for offline replay.

## Commands (Windows PowerShell)

```powershell
# Offline test suite (31 tests)
$env:PYTHONPATH = "src"
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests/integration -v

# Offline end-to-end pipeline (generate -> DAID train/CV -> evaluate -> stress tests -> Adaption export)
$env:PYTHONPATH = "src"
python -m fireline.cli.main --seeds "101,202,303" --max-steps 36 all

# Launch offline Streamlit dashboard
streamlit run app.py

# Optional (run once when online): install LightGBM/XGBoost/pytest & cache real Nilgiris DEM + ERA5
python -m pip install --upgrade lightgbm xgboost pytest
$env:PYTHONPATH = "src"
python -m fireline.cli.main fetch-real
python -m fireline.cli.main train
python -m fireline.cli.main evaluate
```

## Documentation

- [Technical Documentation](docs/TECHNICAL_DOCUMENTATION.md)
- [DRAGO Benchmark & Validation Report](docs/DRAGO_BENCHMARK_REPORT.md)
- [Default Config](configs/default_config.yaml)
