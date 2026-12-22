# Security Threat Model & Defensive Controls — THE FIRELINE: BLACKOUT

## 1. Assets & Trust Boundaries
- **Assets:** Raw benchmark datasets (`data/raw/`), causal blind forecast CSVs (`runs/blind_submissions/`), model artifacts (`models/blackout_daid/`), and firefighting unit dispatch orders (`U1..U6`).
- **Trust Boundaries:**
  1. Untrusted/corrupted external telemetry packets (`thermal_packets.csv`, `weather_packets.csv`) entering the cleaning & causal stream gate.
  2. Local file paths / configuration values passed to CLI or loaders.
  3. Deserialized model artifacts loaded offline.
  4. Ground firefighting crew safety boundary around active burning cells.

## 2. STRIDE Threat Register

| ID | Category | Threat / Abuse Case | Severity | Mitigation | Evidence / Test |
| --- | --- | --- | --- | --- | --- |
| T1 | Tampering | Silent corruption or modification of raw dataset or blind forecast exports | High | Streaming SHA-256 manifest + constant-time `verify_sha256` | `test_blind_submission_integrity_and_coherence` |
| T2 | Elevation of Privilege / RCE | Arbitrary code execution via malicious `.pkl` / `.joblib` model file | Critical | Strict prohibition of pickle-family suffixes; JSON + `np.load(..., allow_pickle=False)` only | `test_pickle_blocked` |
| T3 | Tampering / Info Disclosure | Path traversal (`../`) or null-byte injection in config/file arguments | High | `resolve_safe_path` resolves & enforces workspace root containment | `test_path_traversal_blocked` |
| T4 | Integrity / Repudiation | Future-packet leakage (`available_step > cutoff_step`) invalidating blind evaluation | High | `CausalPacketGate` mints immutable slices + SHA-256 `audit_digest` + runtime assertions | `test_causal_gate_strictly_blocks_future_arrivals`, `test_leakage_guard_raises_on_tampered_slice` |
| T5 | Denial of Service / Poisoning | Sensor spoofing (`-999`, `1.90`, `342 km/h`, `721°`) or biased source drift (`DRONE_B` false flares) hijacking predictions | High | Physical bounds flagging (no blind clipping), Weiszfeld circular median, rock/far-field anchor debiasing, heavy-tail outlier mixture likelihood | `test_circular_median_resists_outliers`, `test_duplicates_and_sentinels_cleaned` |
| T6 | Safety Hazard | Sending ground crews into active fire or exceeding unit speed/capacity/cooldown | Critical | A* risk-blocked traversability + hard-constraint verifier auditing every step | `test_astar_avoids_blocked_fire`, `test_causal_audit_and_zero_hard_violations` |

## 3. Authorized Testing Scope
All security and robustness verification was performed strictly offline against local project code, unit fixtures, and the supplied hackathon benchmark files (`PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`). No external networks or third-party systems were scanned or accessed.
