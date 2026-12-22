# THE FIRELINE — Unified Platform Architecture

**Event:** OOTY HACKS 2026 — Mission 01 (Core) + 12th-Hour Bonus Mission 01 (`PS1: THE BLACKOUT`)  
**Workspace:** `c:\Users\aathi\Desktop\hackthon` *(original `c:\Users\aathi\Desktop\specialquest` retained untouched as backup)*

## 1. Unified Structure (Zero Name Collisions)

```text
c:\Users\aathi\Desktop\hackthon\
├── app.py                         # Single Streamlit st.navigation Command Portal
├── app_pages/
│   ├── overview.py                # Unified Mission Control (Core + Bonus + Adaption audit)
│   ├── core_fireline.py           # Full 6-tab Core Mission — THE FIRELINE
│   └── bonus_blackout.py          # Full 6-tab Bonus Mission — THE BLACKOUT
├── configs/
│   ├── default_config.yaml        # Core CA & evaluation parameters
│   └── blackout_config.yaml       # Bonus partial-observability config (docs_dir -> docs/blackout)
├── src/
│   ├── fireline/                  # Core Mission 01 + DAID v2 + Adaption Labs exporter
│   └── fireline_blackout/         # Bonus Mission 01 (CausalPacketGate, Trust Engine, SIR-PF, U1..U6)
├── data/
│   ├── synthetic/                 # Core 6 synthetic counterfactual scenarios
│   ├── adaption_exports/          # 30 verified multilingual alerts + AutoScientist audit JSON
│   ├── raw/                       # Official PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip (10/10 SHA-256 match)
│   └── processed/                 # Cleaned terrain & data audit report
├── models/
│   ├── local_daid/                # Core DAID v2.0.0 Bayes-ceiling model (SHA-256 verified local joblib)
│   └── blackout_daid/             # Bonus calibrator & transition law (strict zero-pickle JSON/NPZ)
├── runs/
│   ├── latest_eval/               # Core 72-run benchmark, stress tests, replay cache
│   ├── adaption_export/           # Fresh DAID v2 SITREP & alert seed JSONLs
│   ├── evaluation/                # Bonus CAL01 leaderboard, wind ablation, PF diagnostics
│   ├── blind_submissions/         # BLIND01/BLIND02/ALL CSVs (40,960 rows), leakage audit, SHA-256 hashes
│   └── containment/               # Bonus U1..U6 containment benchmark & replay cache
├── docs/
│   ├── TECHNICAL_DOCUMENTATION.md # Core technical documentation
│   ├── DRAGO_BENCHMARK_REPORT.md  # Core v1->v2->Bayes-ceiling & Adaption audit report
│   ├── UNIFIED_ARCHITECTURE.md    # This document
│   └── blackout/                  # Bonus Blueprint PDF, Final Report PDF, Data Dict, Threat Model, Demo Guide
└── tests/
    ├── unit/                      # Core (4 files) + Bonus (2 files)
    └── integration/               # Core (2 files) + Bonus (1 file)
```

## 2. Security & Serialization Trust Boundaries

| Boundary | Core (`fireline`) | Bonus (`fireline_blackout`) |
| --- | --- | --- |
| External/submission artifacts | Native LightGBM `.txt` / XGBoost `.json`/`.ubj` only; pickle-family rejected | Strict zero-pickle policy (JSON/NPZ only) |
| Local trained model | `models/local_daid/` (trusted local joblib, SHA-256 verified pre-load) | `models/blackout_daid/` (JSON/NPZ only, no joblib/pickle) |
| Data ingestion | `yaml.safe_load`, `np.load(..., allow_pickle=False)`, path-traversal guards | `CausalPacketGate` (`available_step <= cutoff_step`), SHA-256 digests |
| Runtime connectivity | 100% offline (`gatherUsageStats = false`, zero external calls) | 100% offline |

## 3. Data Provenance

- **Official Bonus Dataset (`data/raw/`):** Every one of the 10 files inside `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` matched `c:\Users\aathi\Desktop\specialquest\data\raw\` byte-for-byte via SHA-256. Synthetic benchmark only per `PS1_THE_BLACKOUT_Participant_Release.pdf`.
- **Core Counterfactual Scenarios (`data/synthetic/`):** 6 explicitly labeled synthetic scenarios covering ridge, canyon, valley, plateau, multi-ignition, and high-moisture regimes.
- **Adaption Labs Multilingual Alerts (`data/adaption_exports/`):** 30 deduplicated, numerically audited alerts (`en`, `ta`, `ml`, `te`, `hi`) extracted from `multilingual_alert_seeds.jsonl (augmented).json` (`152.6 MB` → `85.9 KB` after removing `99.82%` off-domain filler); reflects DAID v1 `seed=101` snapshot and marked `human_review_required = true`.
