# Competition Pitch & Live Demo Guide — THE FIRELINE: BLACKOUT

## 60-Second Elevator Pitch
When sensors drop out, drones drift with false alarms, packets arrive 120 minutes late, and wind whips around by 120 degrees, standard wildfire trackers fail catastrophically. **THE FIRELINE: BLACKOUT** turns THE FIRELINE into a strictly causal, offline-capable Bayesian defense system: an **unsupervised 3-pillar reliability engine** uses rock cells and peer consensus to catch drifting sensors with zero labels, a **regime-snapping circular wind filter** detects abrupt wind shifts without smearing, a **96-particle causal SIR filter** assimilates delayed packets at their exact measurement time, and a **CVaR uncertainty-aware Hungarian + A\* planner** deploys `U1..U6` safely under unchanged operational limits.

## 5-Minute Live Demo Flow (`streamlit run app.py`)
1. **Tab 1 (CAL01 Reconstruction):** Scrub checkpoints `18 → 42 → 66`. Compare Raw Last-Seen baseline (sparse, noisy, blind spots) vs Flagship Particle Filter posterior + `+60m` cyan truth contours + live `U1..U6` dispatch table.
2. **Tab 2 (BLIND01 / BLIND02 Forecasts):** Switch between `BLIND01` and `BLIND02` at steps `30` and `54` to showcase live source status badges (`POS_BIAS_DRIFT`, `NEG_BIAS_DRIFT`, `PARTIAL_BLACKOUT`), tile blackout heatmaps, and coherent 30/60-minute probability cones.
3. **Tab 3 (Trust, Drift & Wind Shifts):** Show the unsupervised bias/trust curves catching `DRONE_B`'s false-alarm spike and `GROUND_A`'s negative drop, plus the abrupt wind-shift detection lines across all three scenarios.
4. **Tab 4 (Containment Optimizer):** Scrub the side-by-side `greedy_nearest` vs `cvar_uncertainty_hungarian` replay under blackout and highlight `0` hard constraint violations across `U1..U6`.
5. **Tab 5 (Baselines, Ablations & Stress):** Walk through the leaderboard, reliability calibration curves, the **`img_met` wind-convention catch**, and the DAID Leave-One-Cutoff-Out honesty gate.
6. **Tab 6 (Security, Data & Exports):** Show SHA-256 submission hashes, causal leakage audit (`available_step <= cutoff_step` PASS), and non-pickle JSON/NPZ model card.
