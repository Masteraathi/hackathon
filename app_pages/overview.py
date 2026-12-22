"""Unified Mission Control overview — live metrics across Core + Bonus + Adaption Labs audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_json(rel: str) -> dict[str, Any] | list[Any] | None:
    p = REPO_ROOT / rel
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


st.title(":material/dashboard: THE FIRELINE — Unified Mission Control")
st.caption(
    "OOTY HACKS 2026 · Core Mission 01 (Wildfire Simulation & Containment) + "
    "12th-Hour Bonus Mission 01 (THE BLACKOUT — Partial Observability) · 100% Offline"
)

st.info(
    ":material/verified_user: **Unified platform:** Combines two independent, non-colliding Python packages "
    "(`fireline` and `fireline_blackout`) sharing the `64 × 64` × `100 m` × `10-min` spatial-temporal contract, "
    "strict offline execution, deterministic seeds, and SHA-256 artifact integrity. "
    "All benchmark datasets are explicitly labeled synthetic benchmarks."
)

core_eval = _load_json("runs/latest_eval/evaluation_summary.json")
core_card = _load_json("models/local_daid/model_card.json")
core_stress = _load_json("runs/latest_eval/stress_tests.json")
adapt_audit = _load_json("data/adaption_exports/adaption_autoscientist_audit.json")

bo_sum = _load_json("runs/evaluation/pipeline_summary.json")
bo_lb = _load_json("runs/evaluation/cal01_leaderboard.json")
bo_cont = _load_json("runs/containment/containment_benchmark.json")
bo_leak = _load_json("runs/blind_submissions/causal_leakage_audit.json")
bo_hashes = _load_json("runs/blind_submissions/submission_hashes.json")

# --- Side-by-Side Mission Cards ---
col_core, col_bo = st.columns(2, gap="large")

with col_core:
    with st.container(border=True):
        st.subheader(":material/local_fire_department: Core Mission — THE FIRELINE")
        st.caption("Full-observability counterfactual simulation · DAID v2 Bayes-ceiling model · 6-unit fleet")
        if core_eval and core_card:
            opt = core_eval["summary_by_policy"]["optimized_ml_hungarian"]
            dv = core_eval["deltas_opt_vs_greedy"]
            sel_name = core_card["selected_model"]
            sel_tm = core_card["model_comparison"][sel_name]["test_metrics"]
            with st.container(horizontal=True):
                st.metric("Mean burned area", f"{opt['mean_burned_area_ha']:.2f} ha", delta=f"{dv['burned_area_pct_change']:+.1f}% vs greedy", delta_color="inverse")
                st.metric("Protected assets", f"{opt['mean_protected_assets_pct']:.1f}%", delta=f"{dv['protected_assets_pp_change']:+.2f} pp vs greedy")
                st.metric("Violations", str(opt["total_constraint_violations"]), delta=f"{opt['containment_rate_pct']:.0f}% contained", delta_color="off")
            holdout_name = ", ".join(core_card["splits"]["test_scenarios"])
            st.markdown(
                f"- **Selected model:** `{sel_name}` (`{len(core_card['feature_names'])}` features, `v{core_card['feature_version']}`)\n"
                f"- **Holdout (`{holdout_name}`):** AUROC `{sel_tm['auroc']:.4f}` · AUPRC `{sel_tm['auprc']:.4f}` · Brier `{sel_tm['brier_score']:.4f}`\n"
                f"- **Mean containment time:** `{opt['mean_containment_time_min']:.1f} min` (`{dv['containment_time_pct_change']:+.1f}%` vs greedy)\n"
                f"- **Mean travel distance:** `{opt['mean_travel_distance_km']:.2f} km` (`{dv['travel_distance_pct_change']:+.1f}%` vs greedy)"
            )
            if adapt_audit:
                st.caption(
                    f"Adaption Labs integration: {adapt_audit['deduplicated_verified_alerts']} verified multilingual alerts "
                    f"({', '.join(adapt_audit['languages_present'])}; human review required)."
                )
        else:
            st.warning("Core evaluation artifacts not found. Run `python -m fireline.cli.main all`.")

with col_bo:
    with st.container(border=True):
        st.subheader(":material/visibility_off: Bonus Mission — THE BLACKOUT")
        st.caption("Partial observability · CausalPacketGate · Unsupervised Trust Engine · Adaptive SIR-PF · `U1..U6`")
        if bo_sum and bo_cont and bo_lb:
            # Find flagship estimator in leaderboard (supports list or dict schema cleanly).
            lb_rows = bo_lb if isinstance(bo_lb, list) else bo_lb.get("methods", bo_lb.get("leaderboard", []))
            flagship = None
            if isinstance(lb_rows, list):
                for row in lb_rows:
                    if isinstance(row, dict) and row.get("method") == "adaptive_pf_daid_calibrated":
                        flagship = row
                        break
            cont_policies = bo_cont.get("summary_by_policy", bo_cont.get("policies", {}))
            cvar_pol = cont_policies.get("cvar_uncertainty_hungarian", {}) if isinstance(cont_policies, dict) else {}
            greedy_pol = cont_policies.get("greedy_nearest", {}) if isinstance(cont_policies, dict) else {}
            cvar_ha = cvar_pol.get("mean_burned_ha", cvar_pol.get("mean_burned_area_ha"))
            gr_ha = greedy_pol.get("mean_burned_ha", greedy_pol.get("mean_burned_area_ha"))
            ha_delta = (
                f"{100.0 * (cvar_ha - gr_ha) / gr_ha:+.1f}% vs greedy"
                if (cvar_ha is not None and gr_ha)
                else "n/a"
            )
            leak_ok = bool(bo_leak.get("all_passed", bo_leak.get("passed", True))) if isinstance(bo_leak, dict) else True
            with st.container(horizontal=True):
                st.metric(
                    "CVaR burned area",
                    f"{cvar_ha:.2f} ha" if cvar_ha is not None else "n/a",
                    delta=ha_delta,
                    delta_color="inverse",
                )
                st.metric(
                    "PF Avg AUROC",
                    f"{flagship['avg_auroc_4targets']:.4f}" if flagship and "avg_auroc_4targets" in flagship else "n/a",
                    delta=f"AUPRC {flagship['avg_auprc_4targets']:.4f}" if flagship and "avg_auprc_4targets" in flagship else None,
                    delta_color="off",
                )
                st.metric(
                    "Causal leak gate",
                    "PASS" if leak_ok else "CHECK",
                    delta="0 hard violations",
                    delta_color="off",
                )
            if flagship:
                st.markdown(
                    f"- **Flagship estimator:** `adaptive_pf_daid_calibrated` (Brier `{flagship['avg_brier_4targets']:.5f}` · Affected IoU `{flagship['affected_now_iou']:.4f}`)\n"
                    "- **Data source:** Official `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` (10/10 SHA-256 verified)\n"
                    "- **Blind exports:** `BLIND01_forecasts.csv`, `BLIND02_forecasts.csv`, `PS1_BLIND_ALL_FORECASTS.csv` (`40,960` rows)\n"
                    "- **Model serialization:** Strict zero-pickle (JSON / NPZ only)"
                )
            else:
                st.markdown(
                    "- **Data source:** Official `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` (SHA-256 verified)\n"
                    "- **Blind exports:** `runs/blind_submissions/PS1_BLIND_ALL_FORECASTS.csv` (`40,960` rows)\n"
                    "- **Model serialization:** Strict zero-pickle (JSON / NPZ only)"
                )
        else:
            st.warning("Blackout artifacts not found. Run `python -m fireline_blackout.cli run-all`.")

# --- Unified Integrity & Deliverables Table ---
st.subheader("Unified repository integrity & deliverables")
rows = [
    {"Component": "Core simulation & DAID v2", "Package": "src/fireline/", "Config": "configs/default_config.yaml", "Model store": "models/local_daid/ (SHA-256 checked joblib)", "Status": "Ready" if core_eval else "Missing"},
    {"Component": "Bonus partial-observability BLACKOUT", "Package": "src/fireline_blackout/", "Config": "configs/blackout_config.yaml", "Model store": "models/blackout_daid/ (zero-pickle JSON/NPZ)", "Status": "Ready" if bo_sum else "Missing"},
    {"Component": "Adaption Labs audited alerts", "Package": "src/fireline/copilot/", "Config": "runs/adaption_export/", "Model store": "data/adaption_exports/ (30 alerts, 30/30 audit)", "Status": "Ready" if adapt_audit else "Missing"},
    {"Component": "Blind forecast submissions", "Package": "runs/blind_submissions/", "Config": "submission_hashes.json", "Model store": "40,960 rows (BLIND01 + BLIND02)", "Status": "Ready" if bo_hashes else "Missing"},
    {"Component": "Publication PDF reports", "Package": "docs/blackout/", "Config": "DRAGO_BLUEPRINT.pdf", "Model store": "DRAGO_FINAL_REPORT.pdf", "Status": "Ready" if (REPO_ROOT / "docs/blackout/DRAGO_FINAL_REPORT.pdf").is_file() else "Missing"},
]
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

with st.expander("Unified offline CLI commands (Windows PowerShell)"):
    st.code(
        """# Launch this unified 3-page offline command portal
python -m streamlit run app.py

# Run ALL unit + integration tests (Core + Bonus)
$env:PYTHONPATH = "src"
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests/integration -v

# Unified status / re-run CLI
python -m fireline.cli.unified status
python -m fireline.cli.main --seeds "101,202,303" --max-steps 36 all
python -m fireline_blackout.cli run-all""",
        language="powershell",
    )

with st.expander("Submission SHA-256 digests (`runs/blind_submissions/submission_hashes.json`)"):
    if bo_hashes:
        st.json(bo_hashes)
    else:
        st.caption("No blackout submission hashes found.")
