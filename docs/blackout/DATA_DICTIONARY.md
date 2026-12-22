# Data Dictionary & Anomaly Audit — PS1: THE BLACKOUT

> **Provenance:** Extracted directly from `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` (synthetic benchmark only). Raw files in `data/raw/` are strictly read-only and SHA-256 fingerprinted in `data/processed/data_audit_report.json`.

## 1. Spatial & Temporal Geometry (Verified)

| Property | Value | Verification |
| --- | --- | --- |
| Grid dimensions | `64 × 64` (4,096 cells) | Matches `terrain.csv` & `calibration_truth.csv` |
| Cell resolution | `100 m × 100 m` (1.0 ha/cell; 6.4 km × 6.4 km) | `x_m = col * 100`, `y_m = row * 100` (exact 0.0 m error) |
| Cell ID mapping | `C0000`–`C4095` | `idx = int(cell_id[1:])`, `row = idx // 64`, `col = idx % 64` |
| Time step | `10 minutes` | `cutoff_step` 18/30/42/54/66 → 180/300/420/540/660 min |
| Forecast horizons | `3` and `6` steps | `+30 min` and `+60 min` newly affected area |
| Initial ignition | `C2015` | `(row=31, col=31)`, `(x_m=3100, y_m=3100)` |

## 2. Raw Dataset Tables & Observed Faults

| File | Key Columns | Faults Detected & Cleaning Policy |
| --- | --- | --- |
| `core_reference/terrain.csv` | `cell_id, x_m, y_m, elevation, elevation_unit, fuel_density, fuel_moisture, land_cover` | 90 duplicate rows; 186 `ft` elevations converted (`×0.3048`); 70 `-999` fuel sentinels & 130 null moistures imputed via valid medians; 206 `rock` cells set non-burnable (`fuel_density = 0`, 100% match with `burnable`). |
| `core_reference/weather.csv` | `station_id, hour, x_m, y_m, wind_speed, speed_unit, wind_from_deg, temp_c, humidity_pct` | 35 duplicates; mixed `km/h` and `m/s`; 75 null wind speeds. Used solely as hour-0 climatological fallback. |
| `core_reference/historical_transitions.csv` | `scenario_id, fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m, ignited_next_step` | 120 duplicates; 303 null moistures dropped cleanly (`11,817`–`12,000` clean rows across 120 scenarios). |
| `core_reference/resources.csv` | `unit_id, start_cell, speed_m_per_min, capacity_cells, cooldown_min` | Exact 6 units `U1..U6` preserved unchanged (`60–100 m/min`, `6–14` capacity, `25–50 min` cooldown). |
| `thermal_packets.csv` | `scenario_id, packet_id, source_id, cell_id, event_step, available_step, thermal_value, thermal_unit, quality_hint` | 1,354 exact duplicate `packet_id`s removed; `pct` normalized to fraction; `NaN`, `-999`, `-0.35`, `1.35`, `1.90` flagged invalid (never clipped to `0/1`); arrival lag `0–12` steps (p95=`9`). |
| `weather_packets.csv` | `scenario_id, packet_id, station_id, event_step, available_step, x_m, y_m, wind_speed, speed_unit, wind_from_deg, temp_c, humidity_pct` | 171 exact duplicates removed; `km/h→m/s`; out-of-range `wind_speed` (`-999`, `342 km/h`), `wind_from_deg` (`-999`, `400`, `721`), `temp_c` (`-999`), `humidity_pct` (`-999`, `145`) excluded. |
| `calibration_truth.csv` | `scenario_id, cutoff_step, cell_id, burning_now, affected_now, new_affected_3, new_affected_6, burnable` | `CAL01` only (`5 × 4,096 = 20,480` clean rows, 0 nulls, 0 monotonicity violations). |
| `checkpoints.csv` | `scenario_id, cutoff_step, cutoff_minute, forecast_horizon_steps_1, forecast_horizon_steps_2` | 15 checkpoints (`CAL01`, `BLIND01`, `BLIND02` × steps `18, 30, 42, 54, 66`). |

## 3. Sensor Sources (`sensor_sources.csv`)

- `GROUND_A`: fixed 256-node lattice `(row % 4 == 1, col % 4 == 1)`, emits every step.
- `DRONE_A` & `DRONE_B`: mobile infrared samplers, emit every even step (`t = 0, 2, 4, ...`).
- `SAT_A`: broad-area remote infrared, emits every 3rd step (`t = 0, 3, 6, ...`).
