# THE FIRELINE — Unified Wildfire Intelligence Platform

**OOTY HACKS 2026 | THE SUMMIT EXPEDITION**  
Combines **Core Mission 01 (`THE FIRELINE`)**, **12th-Hour Bonus Mission 01 (`THE BLACKOUT`)**, and **Adaption Labs Audited Multilingual Advisories** into one offline, deterministic, reproducible Python platform (`64 × 64` grid, `100 m` cells, `10-min` intervals).

## Launch the Unified Command Portal (Offline)

```powershell
python -m streamlit run app.py
```

Opens 3 integrated views:
1. **Mission control** — Unified live metrics, integrity status, submission SHA-256 digests, and cross-mission summary.
2. **Core — THE FIRELINE** — 6-tab full-observability simulation, DAID v2.0.0 Bayes-ceiling model, stress tests, data audit, verified multilingual alerts (`en`, `ta`, `ml`, `te`, `hi`), and live local runner.
3. **Bonus — THE BLACKOUT** — 6-tab partial-observability platform (`CAL01`, `BLIND01`, `BLIND02`, `CausalPacketGate`, unsupervised 3-pillar trust engine, Adaptive-ESS SIR Particle Filter, wind-shift forensics, `U1..U6` `resources.csv` containment).

## Unified CLI & Test Suite (Windows PowerShell)

```powershell
$env:PYTHONPATH = "src"

# Check all merged artifacts across Core + Bonus + Adaption
python -m fireline.cli.unified status

# Run ALL unit + integration tests (Core + Bonus)
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests/integration -v

# Re-run pipelines independently or together
python -m fireline.cli.unified run-core
python -m fireline.cli.unified run-blackout
python -m fireline.cli.unified run-all
```

## Documentation & Deliverables

- [Unified Architecture & Trust Boundaries](docs/UNIFIED_ARCHITECTURE.md)
- **Core Mission 01:** [Technical Documentation](docs/TECHNICAL_DOCUMENTATION.md) · [DRAGO Benchmark Report (v1 → v2 → Bayes Ceiling)](docs/DRAGO_BENCHMARK_REPORT.md)
- **Bonus Mission 01 (`THE BLACKOUT`):** [DRAGO Final Report PDF](docs/blackout/DRAGO_FINAL_REPORT.pdf) · [DRAGO Blueprint PDF](docs/blackout/DRAGO_BLUEPRINT.pdf) · [Data Dictionary](docs/blackout/DATA_DICTIONARY.md) · [Security Threat Model](docs/blackout/SECURITY_THREAT_MODEL.md) · [Pitch & Demo Guide](docs/blackout/PITCH_AND_DEMO_GUIDE.md)
- **Blind Forecast Submissions:** `runs/blind_submissions/BLIND01_forecasts.csv`, `BLIND02_forecasts.csv`, `PS1_BLIND_ALL_FORECASTS.csv` (`40,960` rows)
