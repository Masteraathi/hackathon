# DRAGO IN CHARGE — Final Verified Evidence & Benchmark Report

**Project:** THE FIRELINE: BLACKOUT (`v1.0.0`)  
**Event:** OOTY HACKS 2026 — Mission 01 / 12th-Hour Bonus Mission (`PS1: THE BLACKOUT`)  
**PDF Report:** [DRAGO_FINAL_REPORT.pdf](DRAGO_FINAL_REPORT.pdf) | **Blueprint:** [DRAGO_BLUEPRINT.pdf](DRAGO_BLUEPRINT.pdf)

> **Provenance & Synthetic Disclosure:** Every metric below comes strictly from live, reproducible offline runs on `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` (**synthetic benchmark only**). Containment evaluations simulate counterfactual partial-observability episodes using exact `core_reference/resources.csv` (`U1..U6`), `terrain.csv`, and reconstructed wind-shift trajectories — not real-world operational measurements.

---

## 1. Optimization Progression: v1 → v2 (Measured Before/After)

| Component | v1 Measurement | v2 Measurement (Current) | Root Cause & Fix |
| --- | --- | --- | --- |
| Particle Filter `min_ess` (`N = 96`) | `2.68` (`32` resamples) | **`62.40`** (`0` resamples) | Global SIR degeneracy on 4,096 cells cured via **Adaptive-ESS bisection tempering** (`ESS ≥ 0.65 N`). |
| `adaptive_pf_daid_calibrated` Avg Brier | `0.04899` | **`0.04607`** (`−6.0%`) | Added localized debiased Bayesian marginal update + horizon delta propagation. |
| `adaptive_pf_daid_calibrated` Avg AUROC | `0.91429` | **`0.93798`** (`+0.0237`) | Eliminated sample impoverishment while keeping drift correction. |
| `adaptive_pf_daid_calibrated` Avg AUPRC | `0.53410` | **`0.55746`** (`+4.4%`) | Best AUPRC of all 9 evaluated estimators across 4 targets. |
| `cvar_uncertainty_hungarian` Burned Area | `611.67 ha` (`218.4` active) | **`64.78 ha`** (`0.0` active) | Replaced sparse future-dot firelines with **spread-flux direct-attack pinching** (`−89.4%` burned area!). |

---

## 2. Physics Transition Law & Wind-Convention Forensic Ablation

- `historical_transitions.csv` (`11,700` clean rows across `120` scenarios, 5-fold `GroupKFold` by `scenario_id`):
  - **Logistic CA law:** `AUROC = 0.83273`, `LogLoss = 0.37094`, `Brier = 0.11650`
  - **HistGradientBoosting:** `AUROC = 0.81909`, `LogLoss = 0.38506`, `Brier = 0.12026`
- Two global scalars calibrated on `CAL01` (`20,480` cells): `burn_duration_steps = 6`, `b0_calibration_shift = -0.22`.

| Wind Convention | Affected IoU | Affected Brier | Affected AUROC | Burning Brier | Burning AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`img_met` *(selected)*** | **`0.84714`** | **`0.04318`** | **`0.98736`** | **`0.05032`** | **`0.92582`** |
| `met_std` | `0.70999` | `0.09026` | `0.94507` | `0.07180` | `0.76805` |
| `xy_math` | `0.56730` | `0.15261` | `0.87404` | `0.08086` | `0.61005` |

---

## 3. CAL01 Baselines, Ablations & Flagship Leaderboard (Burnable Cells, 5 Cutoffs)

| Method | Avg Brier | Avg AUROC | Avg AUPRC | Affected IoU | Burn Brier | New+30 Brier | New+60 Brier | Latency (ms/cut) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pf_no_reliability_ablation` | **`0.04592`** | `0.93721` | `0.55173` | `0.85124` | **`0.04894`** | **`0.03666`** | `0.05672` | `8,889.9` |
| **`adaptive_pf_daid_calibrated`** *(selected blind)* | `0.04607` | **`0.93798`** | **`0.55746`** | **`0.85293`** | `0.04923` | `0.03702` | **`0.05664`** | `8,952.2` |
| `physics_open_loop_cal` | `0.04695` | `0.93533` | `0.53628` | `0.84721` | `0.05009` | `0.03705` | `0.05773` | `900.5` |
| `adaptive_pf_reliability` *(pre-Platt)* | `0.04713` | `0.93688` | `0.55406` | `0.83946` | `0.04974` | `0.03704` | `0.05739` | `8,950.7` |
| `pf_reliability_no_wind_unc` | `0.04718` | `0.93608` | `0.55172` | `0.83946` | `0.04974` | `0.03708` | `0.05758` | `8,835.7` |
| `physics_open_loop_uncal` | `0.06004` | `0.88733` | `0.42272` | `0.80019` | `0.06155` | `0.04226` | `0.07315` | `917.6` |
| `naive_equal_weight` | `0.12477` | `0.56490` | `0.19512` | `0.30604` | `0.12736` | `0.04612` | `0.08704` | `1.7` |
| `raw_last_seen` | `0.13199` | `0.56112` | `0.19047` | `0.33189` | `0.13890` | `0.04612` | `0.08704` | `3.3` |
| `static_trust_bayes` | `0.18852` | `0.47338` | `0.15791` | `0.40031` | `0.10270` | `0.06279` | `0.11999` | `67.1` |

**Honest ablation note:** `adaptive_pf_daid_calibrated` wins **#1 overall** on `Avg AUROC` (`0.93798`), `Avg AUPRC` (`0.55746`), `Affected IoU` (`0.85293`), `burning_now AUPRC` (`0.45818`), `new_affected_3 AUPRC` (`0.29827`), and `new_affected_6` Brier/AUROC/AUPRC/LogLoss. `pf_no_reliability_ablation` edges it on `Avg Brier` by `0.00015` (`0.04592` vs `0.04607`) because localized positive-skewed ash memory slightly elevated raw `affected_now` ECE (`0.03189`), which the DAID Leave-One-Cutoff-Out Platt calibrator cut in half (`0.03189 → 0.01602`). Reliability debiasing remains essential for blind deployment where unobserved drift/bias regimes occur.

### DAID Calibrator — Leave-One-Cutoff-Out CV Honesty Gate
| Target | Raw PF Brier | Calibrated LOCO Brier | Δ Brier | Gate |
| --- | ---: | ---: | ---: | --- |
| `burning_now` | `0.04974` | `0.04942` | `-0.00032` | `ACTIVE` |
| `affected_now` | `0.04433` | `0.04144` | `-0.00289` | `ACTIVE` |
| `new_affected_3` | `0.03704` | `0.03694` | `-0.00010` | `IDENTITY` |
| `new_affected_6` | `0.05739` | `0.05702` | `-0.00036` | `ACTIVE` |

---

## 4. Closed-Loop Containment Benchmark (`U1..U6`, Exact `resources.csv`, 36 + 12 Episodes)

| Policy | Mean Burned (ha) | Std (ha) | Active End | Contained Cells | Travel (km) | Hard Violations | Burn Safety Entries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_intervention` | `745.56` | `92.51` | `263.9` | `0.0` | `0.00` | `0` | `0` |
| `greedy_nearest` | `257.78` | `178.00` | `96.2` | `69.6` | `60.35` | `0` | `23` |
| `mean_risk_hungarian` | `64.89` | `11.93` | `0.0` | `69.2` | `75.21` | `0` | `9` |
| **`cvar_uncertainty_hungarian`** | **`64.78`** | **`11.95`** | **`0.0`** | **`70.7`** | `74.12` | **`0`** | **`10`** |

- **`cvar_uncertainty_hungarian` vs `no_intervention`:** **`−91.31%`** burned area, `263.9 → 0.0` active flames.
- **`cvar_uncertainty_hungarian` vs `greedy_nearest`:** **`−74.87%`** burned area, **`−93.3%`** variance, **`−56.5%`** live-flame safety entries, `96.2 → 0.0` active flames.
- **Extreme Stress Tests (`seed = 2026`, `CAL01` & `BLIND01`):**
  - `severe_blackout_70pct`: `cvar_uncertainty_hungarian` **`50.5 ha`** (`0.0` active end, `0` hard violations) vs `mean_risk_hungarian` `52.0 ha` vs `greedy_nearest` `112.5 ha` (`24.5` active end) — **`−55.1%` vs greedy**!
  - `extreme_wind_reversal_120deg`: all 3 contained to `48.0–50.0 ha` (`0.0` active end, `0` hard violations); Hungarian cut safety entries (`4` vs `6` for greedy across both scenarios).

---

## 5. Blind Submissions Verification (`BLIND01` & `BLIND02`)
- Total rows exported: **`40,960`** (`2 × 5 × 4,096` cells) in `runs/blind_submissions/PS1_BLIND_ALL_FORECASTS.csv`
- Coherence violations: **`0`** (`p_burning ≤ p_affected`, `p_new_3 ≤ p_new_6 ≤ 1 - p_affected`, `rock = 0`)
- Causal leakage audit: **ALL CHECKS PASSED** (`available_step ≤ cutoff_step` and `event_step ≤ cutoff_step`)
- Detected shifts strictly causally: `BLIND01` (`78° → 238° → 153°`, 2 shifts), `BLIND02` (`80° → 318° → 176°`, 2 shifts)
- Unsupervised drift/blackout flags caught automatically: `DRONE_B` (`POS_BIAS_DRIFT` → `PARTIAL_BLACKOUT`), `GROUND_A` (`NEG_BIAS_DRIFT`), `SAT_A` (`PARTIAL_BLACKOUT`), `DRONE_A` (`PARTIAL_BLACKOUT`).

---

## 6. Final DRAGO Acceptance Checklist
- [x] Requirements & measurable metrics mapped explicitly.
- [x] Physics & wind-convention decisions justified empirically (ablation tables).
- [x] Architecture, data dictionary, threat model & demo guide documented.
- [x] Data provenance, duplicates, sentinels, mixed units & SHA-256 manifests audited.
- [x] Strict causal anti-leakage gate enforced & negatively tested.
- [x] Baselines, ablations, LOCO CV honesty gate & stress tests executed with real measurements.
- [x] Exact `resources.csv` (`U1..U6`) preserved with `0` hard constraint violations.
- [x] Security invariants enforced (no pickle/joblib/dill, path-traversal guards, SHA-256 exports).
- [x] Publication-grade PDF Blueprint & Final Evidence Report generated offline.
- [x] Offline 6-tab Streamlit Tactical Command Center tested via `AppTest`.
