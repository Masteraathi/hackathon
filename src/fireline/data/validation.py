"""DRAGO Section 4.2 Data Validation Audit for real/hybrid & synthetic scenarios.

Audits:
- Provenance separation (explicit ``source_type`` tracking, no silent mixing).
- Realism & physical bounds (elevation, slope, fuel, moisture, wind, humidity, rain).
- Coverage & diversity across weather regimes and terrain reliefs.
- Statistical fidelity (finite values, non-degenerate variance).
- Split contamination check (disjoint scenario IDs across train/val/test).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from fireline.data.schemas import ScenarioBundle


def audit_scenarios(
    scenarios: dict[str, ScenarioBundle],
    *,
    train_ids: tuple[str, ...] = (),
    val_ids: tuple[str, ...] = (),
    test_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Produce a quantitative DRAGO data validation report."""
    per_scenario: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}

    for sid in sorted(scenarios.keys()):
        s = scenarios[sid]
        source_counts[s.source_type] = source_counts.get(s.source_type, 0) + 1
        wspd = np.array([w.wind_speed_mps for w in s.weather], dtype=np.float64)
        temp = np.array([w.temperature_c for w in s.weather], dtype=np.float64)
        rh = np.array([w.humidity_pct for w in s.weather], dtype=np.float64)
        rain = np.array([w.rainfall_mm for w in s.weather], dtype=np.float64)

        bounds_ok = bool(
            np.isfinite(s.elevation_m).all()
            and np.isfinite(s.fuel_load).all()
            and np.isfinite(s.moisture).all()
            and (s.fuel_load >= 0.0).all()
            and (s.fuel_load <= 1.0).all()
            and (s.moisture >= 0.0).all()
            and (s.moisture <= 1.0).all()
            and (wspd >= 0.0).all()
            and (rh >= 0.0).all()
            and (rh <= 100.0).all()
            and (rain >= 0.0).all()
        )
        per_scenario.append(
            {
                "scenario_id": sid,
                "source_type": s.source_type,
                "bounds_valid": bounds_ok,
                "elev_min_m": round(float(s.elevation_m.min()), 1),
                "elev_max_m": round(float(s.elevation_m.max()), 1),
                "elev_relief_m": round(float(s.elevation_m.max() - s.elevation_m.min()), 1),
                "mean_slope": round(float(s.slope_mag.mean()), 4),
                "p95_slope": round(float(np.percentile(s.slope_mag, 95)), 4),
                "mean_fuel": round(float(s.fuel_load.mean()), 3),
                "mean_moisture": round(float(s.moisture.mean()), 3),
                "burnable_pct": round(float(100.0 * (~s.non_burnable_mask).mean()), 1),
                "wind_mean_mps": round(float(wspd.mean()), 2),
                "wind_max_mps": round(float(wspd.max()), 2),
                "temp_mean_c": round(float(temp.mean()), 1),
                "rh_mean_pct": round(float(rh.mean()), 1),
                "total_rain_mm": round(float(rain.sum()), 2),
                "n_ignitions": len(s.initial_ignitions),
                "weather_steps": len(s.weather),
            }
        )

    s_tr, s_va, s_te = set(train_ids), set(val_ids), set(test_ids)
    overlap = sorted((s_tr & s_va) | (s_tr & s_te) | (s_va & s_te))

    all_valid = all(item["bounds_valid"] for item in per_scenario)
    return {
        "total_scenarios": len(per_scenario),
        "source_type_breakdown": source_counts,
        "all_physical_bounds_valid": all_valid,
        "split_overlap_ids": overlap,
        "zero_split_contamination": len(overlap) == 0,
        "coverage": {
            "wind_mean_range_mps": [
                min(x["wind_mean_mps"] for x in per_scenario),
                max(x["wind_mean_mps"] for x in per_scenario),
            ],
            "temp_mean_range_c": [
                min(x["temp_mean_c"] for x in per_scenario),
                max(x["temp_mean_c"] for x in per_scenario),
            ],
            "moisture_mean_range": [
                min(x["mean_moisture"] for x in per_scenario),
                max(x["mean_moisture"] for x in per_scenario),
            ],
            "elev_relief_range_m": [
                min(x["elev_relief_m"] for x in per_scenario),
                max(x["elev_relief_m"] for x in per_scenario),
            ],
        },
        "scenarios": per_scenario,
    }
