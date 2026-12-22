"""THE FIRELINE — Interactive Offline Wildfire Simulation & Containment Dashboard.

Strictly offline at runtime: zero external API calls, CDNs, or usage telemetry.
Explicitly distinguishes ``hybrid_real_dem_era5`` (Copernicus DEM GLO-90 + ERA5
historical weather for Nilgiris/Ooty) from ``synthetic`` counterfactual scenarios.
"""

from __future__ import annotations

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from fireline.dashboard.data_access import (
    ADAPTION_DIR,
    MODEL_DIR,
    load_adaption_manifest,
    load_autoscientist_audit,
    load_data_validation,
    load_eval_runs_df,
    load_eval_summary,
    load_manifest,
    load_model_card,
    load_replay_npz,
    load_scenario_bundle,
    load_stress_tests,
    load_verified_multilingual_alerts,
)
from fireline.dashboard.plots import render_fire_state_figure, render_scalar_layer_figure
from fireline.dashboard.plots_3d import build_3d_terrain_deck
from fireline.models.predictor import FireRiskPredictor
from fireline.optimization.constrained import ConstrainedHungarianPlanner
from fireline.optimization.greedy_baseline import GreedyNearestPlanner, NoInterventionPlanner
from fireline.simulation.runner import run_simulation

if not st.session_state.get("_fireline_unified_portal", False):
    st.set_page_config(
        page_title="THE FIRELINE — Wildfire Containment Intelligence",
        page_icon=":material/local_fire_department:",
        layout="wide",
    )


@st.cache_data(max_entries=16)
def _get_scenario(scenario_id: str):
    return load_scenario_bundle(scenario_id)


@st.cache_data(max_entries=4)
def _get_eval_summary():
    return load_eval_summary()


@st.cache_data(max_entries=4)
def _get_eval_df():
    return load_eval_runs_df()


@st.cache_data(max_entries=4)
def _get_manifest():
    return load_manifest()


@st.cache_data(max_entries=4)
def _get_stress():
    return load_stress_tests()


@st.cache_data(max_entries=4)
def _get_validation():
    return load_data_validation()


@st.cache_data(max_entries=4)
def _get_adaption():
    return load_adaption_manifest()


@st.cache_data(max_entries=4)
def _get_multilingual_alerts():
    return load_verified_multilingual_alerts()


@st.cache_data(max_entries=4)
def _get_autoscientist_audit():
    return load_autoscientist_audit()


@st.cache_data(max_entries=4)
def _get_model_card():
    return load_model_card()


@st.cache_data(max_entries=32)
def _get_replay(scenario_id: str, policy_name: str):
    return load_replay_npz(scenario_id, policy_name)


@st.cache_resource
def _get_predictor():
    if (MODEL_DIR / "model_card.json").is_file():
        return FireRiskPredictor(MODEL_DIR)
    return None


# --- Header & Provenance Banner ---
st.title(":material/local_fire_department: THE FIRELINE")
st.caption(
    "Autonomous wildfire simulation & containment intelligence · 64 × 64 grid · 100 m cells · "
    "10-minute intervals · 100% offline runtime"
)

summary = _get_eval_summary()
eval_df = _get_eval_df()
model_card = _get_model_card()
manifest = _get_manifest()
stress = _get_stress()
validation = _get_validation()
adaption = _get_adaption()
ml_alerts = _get_multilingual_alerts()
as_audit = _get_autoscientist_audit()

if summary is None or eval_df is None:
    st.error(
        "No evaluation bundle found under `runs/latest_eval`. "
        "Run `python -m fireline.cli.main all` offline first."
    )
    st.stop()

real_count = validation["source_type_breakdown"].get("hybrid_real_dem_era5", 0) if validation else 0
synth_count = validation["source_type_breakdown"].get("synthetic", 0) if validation else 0

if real_count > 0:
    st.info(
        f":material/public: **Hybrid open-data + synthetic provenance:** "
        f"**{real_count} Nilgiris scenarios** use real cached **Copernicus DEM GLO-90** elevation "
        "(ESA DOI `10.5270/ESA-c5d3d65`) and **ERA5 historical weather** (Open-Meteo, CC BY 4.0) with "
        "explicit terrain-derived fuel/moisture/asset proxies; "
        f"**{synth_count} scenarios** are labeled `synthetic` counterfactual landscapes. "
        "Runtime is 100% offline."
    )
else:
    st.info(
        f":material/science: **Self-contained offline dataset provenance:** "
        f"Running on **{synth_count} validated `synthetic` counterfactual scenarios** (no official hackathon dataset exists). "
        "To also cache real **Copernicus DEM GLO-90 + Open-Meteo ERA5** Nilgiris terrain & weather from an internet-connected shell, run: "
        "`python -m fireline.cli.main fetch-real && python -m fireline.cli.main train && python -m fireline.cli.main evaluate`."
    )

# --- Top KPI Strip ---
d_vs_g = summary["deltas_opt_vs_greedy"]
opt_m = summary["summary_by_policy"]["optimized_ml_hungarian"]

with st.container(horizontal=True):
    st.metric(
        "Mean burned area (optimised)",
        f"{opt_m['mean_burned_area_ha']:.1f} ha",
        delta=(
            f"{d_vs_g['burned_area_pct_change']:+.1f}% vs greedy"
            if d_vs_g["burned_area_pct_change"] is not None
            else "0.0%"
        ),
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Mean containment time",
        f"{opt_m['mean_containment_time_min']:.0f} min",
        delta=(
            f"{d_vs_g['containment_time_pct_change']:+.1f}% vs greedy"
            if d_vs_g["containment_time_pct_change"] is not None
            else None
        ),
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Containment rate",
        f"{opt_m['containment_rate_pct']:.1f}%",
        delta="Across all scenarios & seeds",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Protected assets",
        f"{opt_m['mean_protected_assets_pct']:.1f}%",
        delta=f"{d_vs_g['protected_assets_pp_change']:+.2f} pp vs greedy",
        border=True,
    )
    st.metric(
        "Unit travel distance",
        f"{opt_m['mean_travel_distance_km']:.2f} km",
        delta=(
            f"{d_vs_g['travel_distance_pct_change']:+.1f}% vs greedy"
            if d_vs_g["travel_distance_pct_change"] is not None
            else None
        ),
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Hard constraint violations",
        str(opt_m["total_constraint_violations"]),
        delta="Audited every step",
        delta_color="off",
        border=True,
    )

scenarios_list = summary["scenarios"]

tab_replay, tab_compare, tab_daid, tab_data, tab_alerts, tab_live = st.tabs(
    [
        ":material/map: Simulation replay",
        ":material/compare_arrows: Baseline, ablation & stress tests",
        ":material/psychology: DAID models & calibration",
        ":material/verified_user: Data audit & Adaption export",
        ":material/translate: Multilingual alerts & AutoScientist",
        ":material/play_arrow: Live local runner",
    ]
)

# =====================================================================
# TAB 1 — SIMULATION REPLAY
# =====================================================================
with tab_replay:
    c_ctrl, c_view = st.columns([1.0, 2.3], gap="large")
    with c_ctrl:
        with st.container(border=True):
            st.subheader("Replay controls")
            sel_scen = st.selectbox("Scenario", scenarios_list, index=0, key="replay_scen")
            sel_policy = st.segmented_control(
                "Policy",
                ["no_intervention", "greedy_nearest", "optimized_ml_hungarian", "rolling_horizon_mpc"],
                default="optimized_ml_hungarian",
                key="replay_policy",
            )
            view_mode = st.segmented_control(
                "Map view",
                ["2D tactical", "3D terrain (offline)"],
                default="2D tactical",
                key="replay_view_mode",
            )
            sel_layer = st.selectbox(
                "Grid layer",
                [
                    "Fire state",
                    "ML ignition risk",
                    "Retardant coverage",
                    "Elevation (m)",
                    "Fuel load",
                    "Moisture",
                    "Asset priority",
                ],
                key="replay_layer",
            )
            replay = _get_replay(sel_scen, sel_policy or "optimized_ml_hungarian")
            bundle = _get_scenario(sel_scen)
            if replay is None:
                st.error("Replay bundle missing for this selection.")
                st.stop()

            n_frames = len(replay["fire_states"])
            step_idx = st.slider(
                "Simulation step (×10 min)",
                min_value=0,
                max_value=n_frames - 1,
                value=min(n_frames - 1, max(0, n_frames // 2)),
                key="replay_step",
            )
            w_idx = min(step_idx, len(bundle.weather) - 1)
            weather = bundle.weather[w_idx]

            st.caption(f"**Source:** `{bundle.source_type}` · {bundle.description}")
            with st.container(border=True):
                st.write(f"**Elapsed time:** {step_idx * 10} min")
                st.write(f"**Burned area:** {int(replay['burned_curve'][step_idx])} ha")
                st.write(f"**Active burning:** {int(replay['burning_curve'][step_idx])} cells")
                st.write(f"**Contained / fireline:** {int(replay['contained_curve'][step_idx])} cells")
                st.write(
                    f"**Weather:** {weather.wind_speed_mps:.1f} m/s from {weather.wind_from_deg:.0f}° · "
                    f"{weather.temperature_c:.1f} °C · {weather.humidity_pct:.0f}% RH · {weather.rainfall_mm:.2f} mm"
                )

    with c_view:
        fig_col, curve_col = st.columns([1.25, 1.0], gap="medium")
        with fig_col:
            if view_mode == "3D terrain (offline)":
                deck = build_3d_terrain_deck(
                    replay["fire_states"][step_idx],
                    bundle,
                    risk_map=replay["risk_maps"][step_idx],
                    layer_mode="ML ignition risk" if sel_layer == "ML ignition risk" else "Fire state",
                )
                st.pydeck_chart(deck, width="stretch", height=440)
                st.caption("Drag to orbit · Scroll to zoom · Local WebGL 3D extrusion (`map_provider=None`, `map_style=None`; works offline without API keys)")
            elif sel_layer == "Fire state":
                fig = render_fire_state_figure(
                    replay["fire_states"][step_idx],
                    bundle,
                    title=f"{sel_scen} · {sel_policy} · t={step_idx * 10} min",
                    weather=weather,
                )
            elif sel_layer == "ML ignition risk":
                fig = render_scalar_layer_figure(
                    replay["risk_maps"][step_idx],
                    bundle,
                    title=f"Predicted ignition risk · t={step_idx * 10} min",
                    cmap="magma",
                    vmin=0.0,
                    vmax=1.0,
                    cbar_label="Probability",
                )
            elif sel_layer == "Retardant coverage":
                fig = render_scalar_layer_figure(
                    replay["retardant"][step_idx],
                    bundle,
                    title=f"Retardant coverage · t={step_idx * 10} min",
                    cmap="YlGnBu",
                    vmin=0.0,
                    vmax=1.0,
                    cbar_label="Intensity",
                )
            elif sel_layer == "Elevation (m)":
                fig = render_scalar_layer_figure(
                    bundle.elevation_m,
                    bundle,
                    title=f"Elevation (m) — {bundle.source_type}",
                    cmap="terrain",
                    cbar_label="Metres",
                )
            elif sel_layer == "Fuel load":
                fig = render_scalar_layer_figure(
                    bundle.fuel_load,
                    bundle,
                    title="Vegetation fuel load (proxy)",
                    cmap="YlGn",
                    vmin=0.0,
                    vmax=1.0,
                    cbar_label="Fuel [0–1]",
                )
            elif sel_layer == "Moisture":
                fig = render_scalar_layer_figure(
                    bundle.moisture,
                    bundle,
                    title="Initial fuel moisture (proxy)",
                    cmap="PuBu",
                    vmin=0.0,
                    vmax=0.9,
                    cbar_label="Moisture [0–1]",
                )
            else:
                fig = render_scalar_layer_figure(
                    bundle.asset_priority,
                    bundle,
                    title="High-value asset priority (overlay)",
                    cmap="Oranges",
                    vmin=0.0,
                    vmax=1.0,
                    cbar_label="Priority [0–1]",
                )
            if view_mode != "3D terrain (offline)":
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        with curve_col:
            st.subheader("Burned area progression")
            curve_rows = []
            for p_opt in ("no_intervention", "greedy_nearest", "optimized_ml_hungarian", "rolling_horizon_mpc"):
                r_p = _get_replay(sel_scen, p_opt)
                if r_p is None:
                    continue
                for i, val in enumerate(r_p["burned_curve"]):
                    curve_rows.append({"Minutes": i * 10, "Policy": p_opt, "Burned ha": int(val)})
            curve_df = pd.DataFrame(curve_rows)
            chart = (
                alt.Chart(curve_df)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("Minutes:Q", title="Elapsed minutes"),
                    y=alt.Y("Burned ha:Q", title="Cumulative burned area (ha)"),
                    color=alt.Color(
                        "Policy:N",
                        scale=alt.Scale(
                            domain=["no_intervention", "greedy_nearest", "optimized_ml_hungarian", "rolling_horizon_mpc"],
                            range=["#ef476f", "#ffd166", "#2ec4b6", "#4cc9f0"],
                        ),
                    ),
                    tooltip=["Minutes", "Policy", "Burned ha"],
                )
                .properties(height=360)
            )
            st.altair_chart(chart, width="stretch")

# =====================================================================
# TAB 2 — BASELINE, ABLATION & STRESS TESTS
# =====================================================================
with tab_compare:
    st.subheader("Aggregated paired evaluation (identical initial conditions & RNG seeds)")
    pol_rows = [{"policy": pname, **metrics} for pname, metrics in summary["summary_by_policy"].items()]
    st.dataframe(pd.DataFrame(pol_rows), width="stretch", hide_index=True)

    st.subheader("Side-by-side final burn footprints")
    cmp_scen = st.selectbox("Compare scenario", scenarios_list, index=0, key="cmp_scen")
    cmp_bundle = _get_scenario(cmp_scen)
    col1, col2, col3 = st.columns(3)
    for col, label, pname in (
        (col1, "No intervention", "no_intervention"),
        (col2, "Greedy baseline", "greedy_nearest"),
        (col3, "Optimised (ML + Hungarian + A*)", "optimized_ml_hungarian"),
    ):
        rep = _get_replay(cmp_scen, pname)
        with col:
            if rep is not None:
                fig_c = render_fire_state_figure(
                    rep["fire_states"][-1],
                    cmp_bundle,
                    title=f"{label}\nFinal burned: {int(rep['burned_curve'][-1])} ha",
                    show_legend=False,
                    figsize=(4.2, 4.1),
                )
                st.pyplot(fig_c, width="stretch")
                plt.close(fig_c)

    st.subheader("Burned area by scenario & policy (mean across paired seeds)")
    scen_chart_df = eval_df.groupby(["scenario_id", "policy_name"], as_index=False)["burned_area_ha"].mean()
    bar_chart = (
        alt.Chart(scen_chart_df)
        .mark_bar()
        .encode(
            x=alt.X("scenario_id:N", title="Scenario", axis=alt.Axis(labelAngle=-25)),
            y=alt.Y("burned_area_ha:Q", title="Mean burned area (ha)"),
            xOffset="policy_name:N",
            color=alt.Color(
                "policy_name:N",
                scale=alt.Scale(
                    domain=["no_intervention", "greedy_nearest", "hungarian_no_ml", "optimized_ml_hungarian", "rolling_horizon_mpc"],
                    range=["#ef476f", "#ffd166", "#4cc9f0", "#2ec4b6", "#57cc99"],
                ),
            ),
            tooltip=["scenario_id", "policy_name", alt.Tooltip("burned_area_ha:Q", format=".2f")],
        )
        .properties(height=340)
    )
    st.altair_chart(bar_chart, width="stretch")

    if stress is not None:
        st.subheader("Extreme-condition robustness stress tests")
        st.caption(f"Tested on scenarios: {', '.join(stress['scenarios_tested'])} (seed {stress['seed']})")
        s_rows = [{"stress_regime": k, **v} for k, v in stress["summary"].items()]
        st.dataframe(pd.DataFrame(s_rows), width="stretch", hide_index=True)

    with st.expander("Full per-run evaluation records (CSV)"):
        st.dataframe(eval_df, width="stretch", hide_index=True)

# =====================================================================
# TAB 3 — DAID MODELS & CALIBRATION
# =====================================================================
with tab_daid:
    if model_card is None:
        st.info("No trained model card found at `models/local_daid/model_card.json`.")
    else:
        st.subheader(
            f"Selected model: `{model_card['selected_model']}` · `{model_card['framework']}` "
            f"({model_card.get('serialization', 'verified')})"
        )
        st.caption(
            f"{model_card['split_strategy']} · "
            f"Holdout scenario: `{', '.join(model_card['splits']['test_scenarios'])}` "
            f"(n={model_card['splits']['n_test']:,}) · "
            f"Artifact SHA-256: `{model_card['artifact_sha256'][:16]}…`"
        )

        m_rows = []
        for mname, info in model_card["model_comparison"].items():
            tm = info["test_metrics"]
            cv = info.get("group_cv", {})
            m_rows.append(
                {
                    "model": mname,
                    "framework": info.get("framework", "sklearn"),
                    "cv_auroc": f"{cv['auroc_mean']:.4f} ± {cv['auroc_std']:.4f}" if cv.get("auroc_mean") else "n/a",
                    "cv_auprc": f"{cv['auprc_mean']:.4f} ± {cv['auprc_std']:.4f}" if cv.get("auprc_mean") else "n/a",
                    "holdout_auroc": tm["auroc"],
                    "holdout_auprc": tm["auprc"],
                    "holdout_f1": tm["f1"],
                    "brier": tm["brier_score"],
                    "train_s": info["train_seconds"],
                    "infer_ms": info["test_batch_infer_ms"],
                }
            )
        st.dataframe(pd.DataFrame(m_rows), width="stretch", hide_index=True)

        c_imp, c_cal = st.columns([1.2, 1.0])
        with c_imp:
            st.subheader("Permutation feature importance (holdout AUROC)")
            imp_df = pd.DataFrame(model_card["feature_importance"])
            imp_chart = (
                alt.Chart(imp_df)
                .mark_bar(color="#ff6b35")
                .encode(
                    x=alt.X("mean_importance:Q", title="Mean AUROC drop when permuted"),
                    y=alt.Y("feature:N", sort="-x", title="Feature"),
                    tooltip=["feature", "mean_importance", "std"],
                )
                .properties(height=360)
            )
            st.altair_chart(imp_chart, width="stretch")

        with c_cal:
            st.subheader("Probability calibration curve (holdout)")
            cal_curves = model_card.get("calibration_curves", {})
            cal_rows = []
            for mname, bins in cal_curves.items():
                for b in bins:
                    cal_rows.append(
                        {
                            "Model": mname,
                            "Mean predicted probability": b["mean_predicted_prob"],
                            "Observed ignition fraction": b["fraction_positive"],
                        }
                    )
            if cal_rows:
                diag_df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
                diag = alt.Chart(diag_df).mark_line(strokeDash=[5, 5], color="#90a4ae").encode(x="x:Q", y="y:Q")
                pts = (
                    alt.Chart(pd.DataFrame(cal_rows))
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("Mean predicted probability:Q", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("Observed ignition fraction:Q", scale=alt.Scale(domain=[0, 1])),
                        color="Model:N",
                        tooltip=["Model", "Mean predicted probability", "Observed ignition fraction"],
                    )
                )
                st.altair_chart((diag + pts).properties(height=360), width="stretch")

        if model_card.get("exported_native_models"):
            st.success(
                f"Native non-pickle model artifacts exported & SHA-256 verified: "
                f"`{', '.join(model_card['exported_native_models'].keys())}`"
            )

# =====================================================================
# TAB 4 — DATA AUDIT & ADAPTION EXPORT
# =====================================================================
with tab_data:
    if validation is not None:
        st.subheader("DRAGO data validation & contamination audit")
        st.caption(
            f"Physical bounds valid: **{validation['all_physical_bounds_valid']}** · "
            f"Zero split contamination: **{validation['zero_split_contamination']}** · "
            f"Wind range: {validation['coverage']['wind_mean_range_mps']} m/s · "
            f"Elevation relief range: {validation['coverage']['elev_relief_range_m']} m"
        )
        st.dataframe(pd.DataFrame(validation["scenarios"]), width="stretch", hide_index=True)

    st.subheader("Multi-source preprocessing & defect-cleaning audit")
    dq_rows = []
    for sid, dq in summary["data_quality_reports"].items():
        conv = dq["weather_unit_conversions"]
        dq_rows.append(
            {
                "scenario_id": sid,
                "source_type": dq["source_type"],
                "raw_rows": dq["raw_weather_rows"],
                "clean_rows": dq["clean_weather_rows"],
                "dups_removed": dq["weather_duplicates_removed"],
                "weather_nans": dq["weather_missing_imputed"],
                "weather_clipped": dq["weather_outliers_clipped"],
                "F_to_C": conv.get("temp_F_to_C", 0),
                "kmh_to_mps": conv.get("wind_kmh_to_mps", 0),
                "knots_to_mps": conv.get("wind_knots_to_mps", 0),
                "grid_nans": sum(dq["grid_missing_imputed"].values()),
                "grid_clipped": sum(dq["grid_outliers_clipped"].values()),
            }
        )
    st.dataframe(pd.DataFrame(dq_rows), width="stretch", hide_index=True)

    st.subheader("Adaption Labs offline export (optional SITREP & multilingual copilot)")
    if adaption is not None:
        st.write(
            f"Exported locally to `{ADAPTION_DIR}`: **{adaption['n_sitrep_examples']}** grounded SITREP SFT pairs "
            f"(`sitrep_sft.jsonl`), **{adaption['n_alert_seeds']}** multilingual alert seed templates "
            "(`multilingual_alert_seeds.jsonl` for Tamil/Malayalam/Kannada/Hindi via Expand Your World), "
            "and `adaption_blueprint_policy.json`."
        )
    else:
        st.info("Run `python -m fireline.cli.main evaluate` to generate the Adaption Labs JSONL export.")

    with st.expander("Reproducibility manifest (SHA-256 provenance)"):
        if manifest is not None:
            st.json(manifest)

# =====================================================================
# TAB 5 — MULTILINGUAL ALERTS & AUTOSCIENTIST AUDIT
# =====================================================================
with tab_alerts:
    st.subheader("Offline multilingual wildfire advisories (verified from Adaption Labs)")
    if not ml_alerts:
        st.info("No cleaned alerts found at `data/adaption_exports/verified_multilingual_alerts.json`.")
    else:
        st.warning(
            ":material/warning: **Human-review & provenance notice:** Alerts are `synthetic` simulation "
            "outputs localized via Adaption Labs (`en`, `ta`, `ml`, `te`, `hi`; Kannada `kn` was not returned). "
            "Every numeric value passed automated audit against `evaluation_runs.csv` (`30/30`), "
            "but regional wording requires human review before real-world public safety use."
        )
        ac1, ac2 = st.columns(2)
        alert_scenarios = sorted({a["scenario_id"] for a in ml_alerts})
        sel_a_scen = ac1.selectbox("Scenario", alert_scenarios, index=0, key="alert_scen")
        lang_options = sorted(
            {(a["language_code"], a["language_label"]) for a in ml_alerts if a["scenario_id"] == sel_a_scen}
        )
        lang_map = {code: label for code, label in lang_options}
        sel_a_lang = ac2.selectbox(
            "Language",
            options=list(lang_map.keys()),
            format_func=lambda c: lang_map[c],
            key="alert_lang",
        )
        matched = [a for a in ml_alerts if a["scenario_id"] == sel_a_scen and a["language_code"] == sel_a_lang]
        if matched:
            rec = matched[0]
            gt = rec["ground_truth"]
            with st.container(border=True):
                st.write(f"**{rec['language_label']}** · Numeric audit: **`{'PASS' if rec['numeric_audit_ok'] else 'FAIL'}`** · Source tag corrected: `{rec['raw_source_tag']} → {rec['language_code']}`")
                st.write(
                    f"Source snapshot (`DAID v1`, `seed=101`, `optimized_ml_hungarian`): "
                    f"**{gt['burned_area_ha']} ha** burned · **{gt['protected_assets_pct']}%** assets protected · "
                    f"Contained: **{gt['contained']}** ({gt['containment_time_min']} min)"
                )
                st.markdown(f"> {rec['alert_text']}")
            with st.expander("View Adaption Labs expanded briefing response"):
                st.markdown(rec["briefing_response"])

    if as_audit is not None:
        st.subheader("AutoScientist LoRA adapter & dataset quality audit")
        with st.container(horizontal=True):
            st.metric("Adapter weights", f"{as_audit['source_adapter_size_bytes'] / (1024**2):.1f} MB", delta="Zstd PEFT LoRA", delta_color="off", border=True)
            st.metric("Base model required", "35B (4-bit)", delta="Not runnable on 6 GB GPU", delta_color="inverse", border=True)
            st.metric("Augmented rows audited", f"{as_audit['augmented_total_rows']:,}", delta="99.82% off-domain filtered", delta_color="inverse", border=True)
            st.metric("Verified alerts kept", str(as_audit["deduplicated_verified_alerts"]), delta=f"{as_audit['duplicates_removed']} dups removed", delta_color="off", border=True)
            st.metric("Stale lang tags fixed", str(as_audit["stale_language_tags_corrected"]), delta="Script-verified", delta_color="off", border=True)

        c_loss, c_dom = st.columns(2)
        with c_loss:
            st.caption(
                f"`{as_audit['base_model_required']}` · LoRA `r={as_audit['lora_r']}`, "
                f"`alpha={as_audit['lora_alpha']}`, `dropout={as_audit['lora_dropout']}`, "
                f"{as_audit['num_train_epochs']} epochs ({as_audit['global_steps']} steps)"
            )
            loss_df = pd.DataFrame(as_audit["eval_loss_curve"])
            loss_chart = (
                alt.Chart(loss_df)
                .mark_line(point=True, strokeWidth=2.5, color="#2ec4b6")
                .encode(
                    x=alt.X("epoch:Q", title="Epoch"),
                    y=alt.Y("eval_loss:Q", title="Eval loss", scale=alt.Scale(zero=False)),
                    tooltip=["epoch", "step", "eval_loss"],
                )
                .properties(height=280, title="AutoScientist eval_loss curve")
            )
            st.altair_chart(loss_chart, width="stretch")

        with c_dom:
            dom_rows = [{"domain": k, "rows": v} for k, v in as_audit["domain_breakdown"].items()]
            dom_chart = (
                alt.Chart(pd.DataFrame(dom_rows))
                .mark_bar(color="#ef476f")
                .encode(
                    x=alt.X("rows:Q", title="Row count"),
                    y=alt.Y("domain:N", sort="-x", title="Domain in augmented file"),
                    tooltip=["domain", "rows"],
                )
                .properties(height=280, title="Why filtering mattered (19,999 → 30 alerts)")
            )
            st.altair_chart(dom_chart, width="stretch")

        st.caption(as_audit["quality_caution"])

# =====================================================================
# TAB 6 — LIVE LOCAL RUNNER
# =====================================================================
with tab_live:
    st.subheader("Run a custom offline simulation")
    st.caption("Runs locally using the physics-informed CA kernel, verified risk model, Hungarian assignment, and A* routing.")
    with st.form("live_sim_form"):
        fc1, fc2, fc3, fc4 = st.columns(4)
        live_scen = fc1.selectbox("Scenario", scenarios_list, index=0, key="live_scen")
        live_policy = fc2.selectbox(
            "Strategy",
            ["optimized_ml_hungarian", "hungarian_no_ml", "greedy_nearest", "no_intervention"],
            key="live_policy",
        )
        live_seed = fc3.number_input("Seed", min_value=0, max_value=99999, value=2026, step=1)
        live_steps = fc4.slider("Horizon (×10 min steps)", min_value=10, max_value=48, value=30)
        submitted = st.form_submit_button("Run offline simulation", type="primary")

    if submitted:
        b = _get_scenario(live_scen)
        pred = _get_predictor() if live_policy == "optimized_ml_hungarian" else None
        if live_policy == "no_intervention":
            pl = NoInterventionPlanner()
        elif live_policy == "greedy_nearest":
            pl = GreedyNearestPlanner()
        elif live_policy == "hungarian_no_ml":
            pl = ConstrainedHungarianPlanner(use_ml=False)
        else:
            pl = ConstrainedHungarianPlanner(use_ml=True)

        with st.spinner("Running local simulation..."):
            res = run_simulation(b, pl, seed=int(live_seed), max_steps=int(live_steps), risk_predictor=pred)

        lm = res.metrics
        with st.container(horizontal=True):
            st.metric("Burned area", f"{lm['burned_area_ha']:.1f} ha", border=True)
            st.metric("Containment time", f"{lm['containment_time_min']} min", border=True)
            st.metric("Protected assets", f"{lm['protected_assets_pct']:.2f}%", border=True)
            st.metric("Travel distance", f"{lm['total_travel_distance_km']:.2f} km", border=True)
            st.metric("Violations", str(lm["constraint_violations"]), border=True)

        last_snap = res.snapshots[-1]
        u_pos = [(u.spec.unit_id, u.spec.kind, u.position[0], u.position[1]) for u in last_snap.units]
        fig_live = render_fire_state_figure(
            last_snap.fire_state,
            b,
            title=f"Live run · {live_scen} · {live_policy} · t={last_snap.elapsed_minutes} min",
            weather=last_snap.weather,
            unit_positions=u_pos,
            figsize=(6.2, 5.8),
        )
        st.pyplot(fig_live, width="content")
        plt.close(fig_live)
        st.caption(f"Deterministic replay hash: `{res.replay_hash}` · Runtime: {res.runtime_seconds:.3f} s")
