"""Offline Adaption Labs (adaptionlabs.ai) JSONL dataset & Blueprint exporter.

Prepares clean, strictly grounded SFT/JSONL datasets from verified local
FIRELINE runs for optional ahead-of-time fine-tuning on Adaption Labs:
1. ``sitrep_sft.jsonl`` — for AutoScientist (SFT) to train an exportable,
   offline-served Incident Commander SITREP / briefing copilot.
2. ``adaption_blueprint_policy.json`` — behavioral & factual-grounding rules
   ready to paste into Adaption Labs Blueprint.
3. ``multilingual_alert_seeds.jsonl`` — English alert templates grounded in
   real/hybrid Nilgiris runs for localization via Adaption Labs "Expand Your World"
   (Tamil, Malayalam, Kannada, Hindi).

NO network calls are made; exporting stays 100% local and offline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fireline.core.security import canonical_json_bytes
from fireline.io.artifact_store import atomic_write_bytes

BLUEPRINT_POLICY: dict[str, Any] = {
    "policy_name": "FIRELINE_Tactical_SITREP_Blueprint_v1",
    "purpose": "Govern fine-tuned offline incident-commander briefings and evacuation alerts.",
    "rules": [
        "Cite ONLY exact numeric values present in the structured simulation input (hectares, minutes, km, m/s, percentages, violations).",
        "Never invent coordinates, casualties, agency names, or weather observations not present in the input payload.",
        "Always disclose data provenance (`hybrid_real_dem_era5` vs `synthetic`) and state that the CA model is decision-support only, not life-safety dispatch.",
        "Keep operational briefings concise (under 140 words) with structured sections: STATUS, ACTION, DELTA, LIMITATION.",
        "When generating evacuation/crew alerts, use calm, imperative, unambiguous phrasing suitable for field translation.",
    ],
    "target_languages_for_expand_your_world": ["en", "ta", "ml", "kn", "hi"],
}


def _to_jsonl(records: list[dict[str, Any]]) -> bytes:
    lines = [json.dumps(r, ensure_ascii=False, sort_keys=False) for r in records]
    return ("\n".join(lines) + "\n").encode("utf-8")


def export_adaption_bundle(
    eval_summary: dict[str, Any],
    eval_runs_records: list[dict[str, Any]],
    output_dir: Path | str,
) -> dict[str, Any]:
    """Export Adaption Labs-ready JSONL & Blueprint artifacts locally."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    system_msg = (
        "You are THE FIRELINE tactical briefing assistant. Follow the Blueprint policy: "
        "cite only exact numbers from the provided JSON input, keep responses under 140 words "
        "using sections STATUS / ACTION / DELTA / LIMITATION, and explicitly disclose data provenance."
    )

    # Pair greedy_nearest and optimized_ml_hungarian runs per (scenario_id, seed).
    by_key: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for row in eval_runs_records:
        key = (str(row["scenario_id"]), int(row["seed"]))
        by_key.setdefault(key, {})[str(row["policy_name"])] = row

    sft_records: list[dict[str, Any]] = []
    alert_seeds: list[dict[str, Any]] = []

    for (sid, seed), policies in sorted(by_key.items()):
        if "greedy_nearest" not in policies or "optimized_ml_hungarian" not in policies:
            continue
        g = policies["greedy_nearest"]
        o = policies["optimized_ml_hungarian"]
        ni = policies.get("no_intervention")
        src = str(o.get("source_type", "synthetic"))

        burn_delta_pct = (
            round(100.0 * (float(o["burned_area_ha"]) - float(g["burned_area_ha"])) / float(g["burned_area_ha"]), 1)
            if float(g["burned_area_ha"]) > 0
            else 0.0
        )
        asset_delta_pp = round(float(o["protected_assets_pct"]) - float(g["protected_assets_pct"]), 2)
        dist_delta_km = round(float(o["total_travel_distance_km"]) - float(g["total_travel_distance_km"]), 2)

        input_payload = {
            "scenario_id": sid,
            "seed": seed,
            "source_type": src,
            "horizon_min": int(o["horizon_minutes"]),
            "no_intervention_burned_ha": float(ni["burned_area_ha"]) if ni else None,
            "greedy_nearest": {
                "burned_area_ha": float(g["burned_area_ha"]),
                "containment_time_min": int(g["containment_time_min"]),
                "contained": bool(g["contained_flag"]),
                "protected_assets_pct": float(g["protected_assets_pct"]),
                "travel_distance_km": float(g["total_travel_distance_km"]),
                "payload_used": int(g["payload_used"]),
                "violations": int(g["constraint_violations"]),
            },
            "optimized_ml_hungarian": {
                "burned_area_ha": float(o["burned_area_ha"]),
                "containment_time_min": int(o["containment_time_min"]),
                "contained": bool(o["contained_flag"]),
                "protected_assets_pct": float(o["protected_assets_pct"]),
                "travel_distance_km": float(o["total_travel_distance_km"]),
                "payload_used": int(o["payload_used"]),
                "violations": int(o["constraint_violations"]),
            },
        }

        contained_word = "CONTAINED" if o["contained_flag"] else "ACTIVE"
        assistant_msg = (
            f"STATUS: Scenario `{sid}` (seed {seed}, source `{src}`) is {contained_word} at "
            f"{o['containment_time_min']} min with {o['burned_area_ha']} ha burned and "
            f"{o['protected_assets_pct']}% of asset priority preserved.\n"
            f"ACTION: Coordinated fleet (`optimized_ml_hungarian`) executed {o['payload_used']} "
            f"suppression actions over {o['total_travel_distance_km']} km with "
            f"{o['constraint_violations']} hard constraint violations.\n"
            f"DELTA: vs `greedy_nearest` ({g['burned_area_ha']} ha, {g['protected_assets_pct']}% assets, "
            f"{g['total_travel_distance_km']} km): burned area {burn_delta_pct:+.1f}%, "
            f"assets {asset_delta_pp:+.2f} pp, travel {dist_delta_km:+.2f} km.\n"
            f"LIMITATION: Decision-support simulation only (`{src}`); verify with field authorities before real dispatch."
        )

        sft_records.append(
            {
                "id": f"{sid}_s{seed}",
                "source_type": src,
                "messages": [
                    {"role": "system", "content": system_msg},
                    {
                        "role": "user",
                        "content": (
                            "Generate a grounded tactical SITREP comparing `optimized_ml_hungarian` "
                            "against `greedy_nearest` for this FIRELINE run:\n"
                            + json.dumps(input_payload, ensure_ascii=False)
                        ),
                    },
                    {"role": "assistant", "content": assistant_msg},
                ],
            }
        )

        # Keep one concise multilingual alert seed per scenario (first seed).
        if not any(a["scenario_id"] == sid for a in alert_seeds):
            alert_seeds.append(
                {
                    "scenario_id": sid,
                    "language": "en",
                    "source_type": src,
                    "alert_template": (
                        f"WILDFIRE ADVISORY ({sid}): Simulated spread reached {o['burned_area_ha']} hectares. "
                        f"Status: {contained_word}. {o['protected_assets_pct']}% of priority zones remain protected. "
                        "Keep access roads clear for firefighting units and follow local forest department instructions. "
                        "[SIMULATION OUTPUT — NOT AN ACTIVE EMERGENCY]"
                    ),
                }
            )

    atomic_write_bytes(out_dir / "sitrep_sft.jsonl", _to_jsonl(sft_records))
    atomic_write_bytes(out_dir / "multilingual_alert_seeds.jsonl", _to_jsonl(alert_seeds))
    atomic_write_bytes(out_dir / "adaption_blueprint_policy.json", canonical_json_bytes(BLUEPRINT_POLICY))

    export_manifest = {
        "target_platform": "https://adaptionlabs.ai/app",
        "offline_notice": "Exported locally. Upload manually only if competition/data-sharing rules permit.",
        "n_sitrep_examples": len(sft_records),
        "n_alert_seeds": len(alert_seeds),
        "data_source_type": eval_summary.get("source_type", "unknown"),
        "files": [
            "sitrep_sft.jsonl",
            "multilingual_alert_seeds.jsonl",
            "adaption_blueprint_policy.json",
        ],
    }
    atomic_write_bytes(out_dir / "adaption_export_manifest.json", canonical_json_bytes(export_manifest))
    return export_manifest
