"""6-Tab Offline Tactical Command Center — THE FIRELINE: BLACKOUT (PS1 Bonus Mission)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from fireline_blackout.visualization.plots import (
    plot_cal01_reconstruction_panel,
    plot_calibration_curves,
    plot_containment_bars,
    plot_leaderboard_comparison,
    plot_replay_frame,
    plot_trust_and_drift_timeline,
    plot_weather_wind_shift,
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def render_app(root: Path, *, configure_page: bool = True) -> None:
    if configure_page:
        st.set_page_config(
            page_title="THE FIRELINE: BLACKOUT | Command Center",
            page_icon="🔥",
            layout="wide",
            initial_sidebar_state="expanded",
        )

    st.markdown(
        """
        <style>
          .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
          div[data-testid="stMetric"] {
            background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px 14px;
          }
          .badge-synth {
            display:inline-block; background:#2b2112; color:#ffd166; border:1px solid #b0892e;
            border-radius:6px; padding:3px 9px; font-size:0.78rem; font-weight:600;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )

    eval_dir = root / "runs" / "evaluation"
    blind_dir = root / "runs" / "blind_submissions"
    cont_dir = root / "runs" / "containment"
    proc_dir = root / "data" / "processed"
    model_dir = root / "models" / "blackout_daid"

    if not (eval_dir / "pipeline_summary.json").is_file():
        st.error("Pipeline artifacts not found. Run `python -m fireline_blackout.cli run-all` first.")
        return

    summary = _read_json(eval_dir / "pipeline_summary.json")
    leaderboard = _read_json(eval_dir / "cal01_leaderboard.json")
    rel_bins = _read_json(eval_dir / "cal01_reliability_bins.json")
    wind_abl = _read_json(eval_dir / "cal01_wind_ablation.json")
    pf_diags = _read_json(eval_dir / "cal01_pf_diagnostics.json")
    cal_trust_tl = _read_json(eval_dir / "cal01_trust_timeline.json")
    cal_weather = _read_json(eval_dir / "cal01_weather_series.json")
    blind_sum = _read_json(blind_dir / "blind_summary.json")
    blind_weather = _read_json(blind_dir / "blind_weather_series.json")
    blind_trust = _read_json(blind_dir / "blind_trust_timelines.json")
    leak_audit = _read_json(blind_dir / "causal_leakage_audit.json")
    sub_hashes = _read_json(blind_dir / "submission_hashes.json")
    cont_report = _read_json(cont_dir / "containment_benchmark.json")
    cal_orders = _read_json(cont_dir / "cal01_checkpoint_orders.json")
    blind_orders = _read_json(cont_dir / "blind_checkpoint_orders.json")
    replay_meta = _read_json(cont_dir / "replay_meta.json")
    data_audit = _read_json(proc_dir / "data_audit_report.json")
    model_card = _read_json(model_dir / "model_card.json")

    cal_maps = np.load(eval_dir / "cal01_maps.npz", allow_pickle=False)
    blind_maps = np.load(blind_dir / "blind_maps.npz", allow_pickle=False)
    replay_states = np.load(cont_dir / "replay_states.npz", allow_pickle=False)

    # Sidebar
    with st.sidebar:
        st.title("🔥 THE FIRELINE")
        st.caption("BLACKOUT EDITION • PS1 Bonus Mission")
        st.markdown('<span class="badge-synth">SYNTHETIC BENCHMARK ONLY</span>', unsafe_allow_html=True)
        st.divider()
        top = summary["cal01_top_method"]
        st.metric("Top Method", top["method"].replace("adaptive_pf_", "PF-"))
        st.metric("CAL01 Avg Brier (4 targets)", f"{top['avg_brier_4targets']:.4f}")
        st.metric("CAL01 Avg AUROC (4 targets)", f"{top['avg_auroc_4targets']:.4f}")
        st.metric("Causal Leakage Checks", "PASS ✅" if leak_audit["all_checks_passed"] else "FAIL")
        st.metric("Coherence Violations", str(summary["blind_total_coherence_violations"]))
        st.metric("Pipeline Runtime", f"{summary['runtime_s']:.1f} s")
        st.divider()
        st.caption("Offline Mode: 100% Local • No Pickle • SHA-256 Verified")

    st.markdown("## THE FIRELINE: BLACKOUT — Resilient Wildfire Intelligence")
    st.caption(
        "OOTY HACKS 2026 | Mission 01 / 12th-Hour Bonus Mission • 64 × 64 Grid • 100 m Resolution • 10-min Interval • "
        "Strict Causality (`available_step ≤ cutoff_step`)"
    )

    tabs = st.tabs([
        "1. CAL01 Reconstruction",
        "2. BLIND01 / BLIND02 Forecasts",
        "3. Trust, Drift & Wind Shifts",
        "4. Containment Optimizer",
        "5. Baselines, Ablations & Stress",
        "6. Security, Data & Exports",
    ])

    # TAB 1: CAL01 Reconstruction vs Truth
    with tabs[0]:
        k = st.select_slider("Select CAL01 Checkpoint Step", options=[18, 30, 42, 54, 66], value=42)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("True Burning / Affected", f"{int(cal_maps[f'k{k}_true_burn'].sum())} / {int(cal_maps[f'k{k}_true_aff'].sum())}")
        c2.metric("PF Expected Burn / Aff", f"{cal_maps[f'k{k}_pf_burn'].sum():.1f} / {cal_maps[f'k{k}_pf_aff'].sum():.1f}")
        c3.metric("True vs PF +60m New", f"{int(cal_maps[f'k{k}_true_new6'].sum())} vs {cal_maps[f'k{k}_pf_new6'].sum():.1f}")
        diag = next(d for d in pf_diags if d["cutoff_step"] == k)
        c4.metric("PF ESS / Latency", f"{diag['final_ess']:.1f} / {diag['latency_ms']:.0f} ms")

        fig = plot_cal01_reconstruction_panel(
            cal_maps[f"k{k}_true_aff"], cal_maps[f"k{k}_true_burn"], cal_maps[f"k{k}_raw_burn"],
            cal_maps[f"k{k}_pf_aff"], cal_maps[f"k{k}_pf_burn"], cal_maps[f"k{k}_pf_new6"],
            cal_maps[f"k{k}_true_new6"], cal_maps[f"k{k}_pf_unc"], cutoff_step=k,
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        st.markdown("#### Recommended Checkpoint Dispatch Orders (`U1..U6`, Exact `resources.csv` Constraints)")
        ord_row = next(o for o in cal_orders if o["cutoff_step"] == k)
        st.dataframe(pd.DataFrame(ord_row["orders"]), width="stretch", hide_index=True)

    # TAB 2: BLIND01 / BLIND02 Forecasts
    with tabs[1]:
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            bsid = st.selectbox("Blind Scenario", ["BLIND01", "BLIND02"])
        with b_col2:
            bk = st.select_slider("Blind Checkpoint Step", options=[18, 30, 42, 54, 66], value=42, key="blind_k")

        bs_info = next(x for x in blind_sum if x["scenario_id"] == bsid and x["cutoff_step"] == bk)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Expected Burning", f"{bs_info['expected_burning_cells']:.1f} cells")
        m2.metric("Expected Affected", f"{bs_info['expected_affected_cells']:.1f} cells")
        m3.metric("Expected New (+30 / +60m)", f"{bs_info['expected_new_3_cells']:.1f} / {bs_info['expected_new_6_cells']:.1f}")
        m4.metric("Wind (deg / m/s)", f"{bs_info['current_wind_from_deg']:.0f}° / {bs_info['current_wind_ms']:.1f}")

        st.markdown("**Live Source Reliability Status:** " + " • ".join(f"`{s}`: **{st_v}**" for s, st_v in bs_info["source_status"].items()))
        pfx = f"{bsid}_k{bk}"
        fig_b, axes = plt.subplots(2, 3, figsize=(13.0, 6.2), facecolor="#0d1117")
        items = [
            (blind_maps[f"{pfx}_burn"], "inferno", 0, 1, "P(burning_now)"),
            (blind_maps[f"{pfx}_aff"], "plasma", 0, 1, "P(affected_now)"),
            (blind_maps[f"{pfx}_new3"], "YlOrRd", 0, 1, "P(new_affected_3 / +30m)"),
            (blind_maps[f"{pfx}_new6"], "YlOrRd", 0, 1, "P(new_affected_6 / +60m)"),
            (blind_maps[f"{pfx}_unc"], "viridis", 0, 0.65, "Uncertainty (std)"),
            (blind_maps[f"{pfx}_blk"], "magma", 0, 1, "Tile Blackout Severity"),
        ]
        for ax, (arr, cmap, vmin, vmax, title) in zip(axes.ravel(), items):
            ax.set_facecolor("#161b22")
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_title(title, color="#e6edf3", fontsize=9.8, fontweight="bold")
            ax.tick_params(colors="#8b949e", labelsize=7)
            cb = fig_b.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(colors="#8b949e", labelsize=7)
        fig_b.suptitle(f"{bsid} @ Step {bk} ({bk*10} min) — Strictly Causal Blind Forecasts", color="#e6edf3", fontsize=11.5, fontweight="bold")
        fig_b.tight_layout(rect=[0, 0, 1, 0.95])
        st.pyplot(fig_b, width="stretch")
        plt.close(fig_b)

        st.markdown("#### Recommended Blind Checkpoint Containment Dispatch (`U1..U6`)")
        bo = next(o for o in blind_orders if o["scenario_id"] == bsid and o["cutoff_step"] == bk)
        st.dataframe(pd.DataFrame(bo["orders"]), width="stretch", hide_index=True)

        st.markdown("#### All Blind Checkpoint Summary")
        st.dataframe(pd.DataFrame(blind_sum).drop(columns=["pf_diag", "source_status"]), width="stretch", hide_index=True)

    # TAB 3: Trust, Drift & Wind Shifts
    with tabs[2]:
        sc_sel = st.selectbox("Inspect Scenario Telemetry", ["CAL01", "BLIND01", "BLIND02"])
        tl_recs = cal_trust_tl if sc_sel == "CAL01" else blind_trust[sc_sel]
        ws_ser = cal_weather if sc_sel == "CAL01" else blind_weather[sc_sel]
        f_tr = plot_trust_and_drift_timeline(tl_recs, scenario_id=sc_sel)
        st.pyplot(f_tr, width="stretch")
        plt.close(f_tr)
        f_w = plot_weather_wind_shift(ws_ser, scenario_id=sc_sel)
        st.pyplot(f_w, width="stretch")
        plt.close(f_w)

    # TAB 4: Dynamic Containment Optimizer
    with tabs[3]:
        st.info(cont_report["disclaimer"])
        f_cb = plot_containment_bars(cont_report["summary_by_policy"])
        st.pyplot(f_cb, width="stretch")
        plt.close(f_cb)
        st.dataframe(pd.DataFrame(cont_report["summary_by_policy"]).T.reset_index().rename(columns={"index": "policy"}), width="stretch", hide_index=True)

        st.markdown("#### Side-by-Side Replay (CAL01, Seed 101, Partial Observability)")
        g_meta = replay_meta["CAL01__greedy_nearest"]
        c_meta = replay_meta["CAL01__cvar_uncertainty_hungarian"]
        idx_f = st.slider("Replay Frame", 0, len(g_meta) - 1, min(6, len(g_meta) - 1))
        rc1, rc2 = st.columns(2)
        with rc1:
            fg = plot_replay_frame(
                replay_states["CAL01__greedy_nearest_states"][idx_f],
                g_meta[idx_f]["units"],
                title=f"Greedy Nearest @ step {g_meta[idx_f]['step']} ({g_meta[idx_f]['burned_ha']:.1f} ha)",
                wind_from_deg=g_meta[idx_f]["wind_from_deg"], wind_speed_mps=g_meta[idx_f]["wind_speed_mps"],
            )
            st.pyplot(fg, width="stretch")
            plt.close(fg)
        with rc2:
            fc = plot_replay_frame(
                replay_states["CAL01__cvar_uncertainty_hungarian_states"][idx_f],
                c_meta[idx_f]["units"],
                title=f"CVaR Uncertainty Hungarian @ step {c_meta[idx_f]['step']} ({c_meta[idx_f]['burned_ha']:.1f} ha)",
                wind_from_deg=c_meta[idx_f]["wind_from_deg"], wind_speed_mps=c_meta[idx_f]["wind_speed_mps"],
            )
            st.pyplot(fc, width="stretch")
            plt.close(fc)

        st.markdown("#### Stress Tests (Severe 70% Blackout & 120° Wind Reversal)")
        st.json(cont_report["stress_summary"])

    # TAB 5: Baselines, Ablations & Calibration
    with tabs[4]:
        f_lb = plot_leaderboard_comparison(leaderboard)
        st.pyplot(f_lb, width="stretch")
        plt.close(f_lb)
        st.markdown("#### Full CAL01 Benchmark Table (All 4 Targets + Latency)")
        st.dataframe(pd.DataFrame(leaderboard), width="stretch", hide_index=True)

        c_a, c_b = st.columns([1.2, 1.0])
        with c_a:
            f_cal = plot_calibration_curves(rel_bins)
            st.pyplot(f_cal, width="stretch")
            plt.close(f_cal)
        with c_b:
            st.markdown("#### Wind-Convention Forensic Ablation (`CAL01`)")
            st.dataframe(pd.DataFrame(wind_abl), width="stretch", hide_index=True)
            st.markdown("#### DAID Calibrator Leave-One-Cutoff-Out CV Gate")
            st.dataframe(pd.DataFrame(summary["daid_loco_report"]).T.reset_index().rename(columns={"index": "target"}), width="stretch", hide_index=True)

    # TAB 6: Security, Data Audit & Exports
    with tabs[5]:
        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("#### Submission SHA-256 Hashes")
            st.json(sub_hashes)
            st.markdown("#### Model Card (Non-Pickle JSON/NPZ)")
            st.json(model_card)
        with sc2:
            st.markdown("#### Data Cleaning & Quality Audit")
            st.json({k: v for k, v in data_audit.items() if k != "raw_file_manifest"})
            st.markdown("#### Causal Leakage Audit (Zero Future Packets)")
            st.dataframe(pd.DataFrame(leak_audit["blind"]), width="stretch", hide_index=True)
