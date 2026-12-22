# DRAGO IN CHARGE — Engineering Blueprint: THE FIRELINE: BLACKOUT

**Mission:** COMMAND • ENGINEER • OPTIMIZE • DELIVER  
**Event:** OOTY HACKS 2026 — THE SUMMIT EXPEDITION (19–20 Dec 2026)  
**Problem Statement:** Mission 01 / 12th-Hour Bonus Mission — *THE BLACKOUT: Resilient Wildfire Intelligence Under Partial Observability*  
**Data Notice:** Synthetic benchmark only (`PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`).  
**Rendered PDF:** [DRAGO_BLUEPRINT.pdf](DRAGO_BLUEPRINT.pdf)

## 1. Architecture Summary
1. **Read-Only Raw Manifest & Cleaning (`data/`):** SHA-256 verification of all 10 CSVs; `ft→m`, `km/h→m/s`, `pct→fraction`; exact deduplication; explicit flagging of `-999`, `NaN`, `-0.35`, `1.35`, `1.90`, `342 km/h`, `400°/721°`, `145% RH` without silent clipping; `rock` cells set non-burnable (`burnable == 0`).
2. **Causal Packet Gate (`data/stream.py`):** Hard runtime boundary ensuring `available_step <= cutoff_step` and `event_step <= cutoff_step`, minting immutable `CausalPacketSlice` objects with canonical SHA-256 `audit_digest`.
3. **Robust Weather Filter & Wind-Shift Detector (`physics/weather_filter.py`):** Weiszfeld circular geometric median + MAD-trimmed scalar medians + change-point snapping (`≥38°`) + verified `img_met` wind-vector mapping `(dr = +cos(wt), dc = +sin(wt))`.
4. **Unsupervised 3-Pillar Sensor Trust Engine (`reliability/trust_engine.py`):**
   - Pillar 1: Physical anchor debiasing on non-burnable `rock` cells + far-field physics prior (`P < 0.02`).
   - Pillar 2: Rolling cross-source peer consensus residual + `quality_hint` regime drift.
   - Pillar 3: Nominal cadence drop ratio + `4×4` spatial tile blackout map.
5. **Adaptive Reliability-Aware Causal Particle Filter (`inference/particle_filter.py`):** 96-particle vectorized SIR-PF with delayed packet assimilation at exact `event_step`, debiased heavy-tail outlier-mixture likelihood, ESS-triggered systematic resampling, and per-particle spread shift jitter.
6. **Probabilistic Forecaster & DAID Calibrator (`inference/forecaster.py`):** 240-trajectory Monte Carlo rollouts propagating wind-speed drift and wind-shift jump hazard across `+30 min` / `+60 min` horizons; compact L2 Platt calibrator gated by Leave-One-Cutoff-Out CV; strict probability coherence enforcement (`p_burn ≤ p_aff`, `p_new_3 ≤ p_new_6 ≤ 1 - p_aff`, `rock = 0`).
7. **Dynamic Containment Optimizer (`optimization/`):** Exact `resources.csv` (`U1..U6`) constraints preserved unchanged; risk-aware 8-neighbor A\* + gated SciPy Hungarian assignment maximizing CVaR uncertainty-aware intercept value.
8. **Offline Delivery & Security:** Zero pickle/joblib/dill; path-traversal guards; SHA-256 manifests; 6-tab offline Streamlit tactical command dashboard; headless Edge/Chrome PDF reports.

## 2. Editable Links
- Data Dictionary: [DATA_DICTIONARY.md](DATA_DICTIONARY.md)
- Security Threat Model: [SECURITY_THREAT_MODEL.md](SECURITY_THREAT_MODEL.md)
- Pitch & Live Demo Guide: [PITCH_AND_DEMO_GUIDE.md](PITCH_AND_DEMO_GUIDE.md)
- Final Measured Evidence Report: [DRAGO_FINAL_REPORT.md](DRAGO_FINAL_REPORT.md) / [DRAGO_FINAL_REPORT.pdf](DRAGO_FINAL_REPORT.pdf)
