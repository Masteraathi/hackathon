"""High-contrast tactical visualizations for PS1: THE BLACKOUT."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

DARK_BG = "#0d1117"
PANEL_BG = "#161b22"
TEXT_FG = "#e6edf3"
MUTED_FG = "#8b949e"
GRID_COL = "#30363d"
ACCENT = "#ff6b35"
CYAN = "#2ec4b6"
GOLD = "#ffd166"
RED = "#ff4d6d"
GREEN = "#52b788"
BLUE = "#4cc9f0"

SRC_COLORS = {
    "DRONE_A": BLUE,
    "DRONE_B": ACCENT,
    "GROUND_A": GREEN,
    "SAT_A": GOLD,
}

STATE_COLORS = ["#1b3a2f", "#ff5a1f", "#2f2926", "#2ec4b6", "#3d5a80"]
STATE_CMAP = mcolors.ListedColormap(STATE_COLORS)
STATE_NORM = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], STATE_CMAP.N)


def plot_cal01_reconstruction_panel(
    true_aff: np.ndarray,
    true_burn: np.ndarray,
    raw_burn: np.ndarray,
    pf_aff: np.ndarray,
    pf_burn: np.ndarray,
    pf_new6: np.ndarray,
    true_new6: np.ndarray,
    unc_map: np.ndarray,
    *,
    cutoff_step: int,
    figsize: tuple[float, float] = (13.0, 6.2),
) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=figsize, facecolor=DARK_BG)
    panels = [
        (true_aff + true_burn, "magma", 0, 2, f"Ground Truth (Step {cutoff_step})", "0=Unb, 1=Out, 2=Burn"),
        (raw_burn, "inferno", 0, 1, "Baseline: Raw Last-Seen Burn", "Thermal P(burn)"),
        (pf_burn, "inferno", 0, 1, "Flagship PF: P(burning_now)", "Posterior P(burn)"),
        (pf_aff, "plasma", 0, 1, "Flagship PF: P(affected_now)", "Posterior P(aff)"),
        (pf_new6, "YlOrRd", 0, 1, "Forecast: P(new_affected_6 / +60m)", "New spread (+60m)"),
        (unc_map, "viridis", 0, 0.65, "Uncertainty (Bernoulli + Blackout)", "Std dev"),
    ]
    for ax, (data, cmap, vmin, vmax, title, clbl) in zip(axes.ravel(), panels):
        ax.set_facecolor(PANEL_BG)
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        if "P(new_affected_6" in title:
            ax.contour(true_new6, levels=[0.5], colors=[CYAN], linewidths=0.8, alpha=0.85)
        elif "P(affected_now)" in title:
            ax.contour(true_aff, levels=[0.5], colors=[CYAN], linewidths=0.8, alpha=0.85)
        ax.set_title(title, color=TEXT_FG, fontsize=9.8, fontweight="bold", pad=6)
        ax.tick_params(colors=MUTED_FG, labelsize=7)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(colors=MUTED_FG, labelsize=7)
        cbar.set_label(clbl, color=MUTED_FG, fontsize=7.5)
    fig.suptitle(
        f"CAL01 Hidden-State Reconstruction & 60-Min Forecast — Checkpoint Step {cutoff_step} ({cutoff_step*10} min)  [cyan contour = truth]",
        color=TEXT_FG, fontsize=11.5, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_trust_and_drift_timeline(
    timeline_records: list[dict],
    *,
    scenario_id: str,
    figsize: tuple[float, float] = (12.0, 4.3),
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=figsize, facecolor=DARK_BG)
    sources = sorted({r["source_id"] for r in timeline_records})
    for src in sources:
        recs = sorted([r for r in timeline_records if r["source_id"] == src], key=lambda x: x["step"])
        xs = [r["step"] for r in recs]
        c = SRC_COLORS.get(src, "#ffffff")
        axes[0].plot(xs, [r["bias_est"] for r in recs], label=src, color=c, lw=2.0)
        axes[1].plot(xs, [r["trust_weight"] for r in recs], label=src, color=c, lw=2.0)
        axes[2].plot(xs, [r["packet_rate_ratio"] for r in recs], label=src, color=c, lw=2.0)

    meta = [
        (axes[0], "Estimated Additive Bias b_s(t)", "Bias (fraction)", True),
        (axes[1], "Adaptive Source Trust Weight", "Weight [0.2–1.0]", False),
        (axes[2], "Packet Arrival Rate Ratio", "Ratio vs nominal", False),
    ]
    for ax, title, yl, zero_line in meta:
        ax.set_facecolor(PANEL_BG)
        if zero_line:
            ax.axhline(0.0, color=MUTED_FG, lw=0.9, ls="--")
        else:
            ax.axhline(0.68 if "Rate" in title else 0.72, color=RED, lw=0.9, ls=":")
        ax.grid(True, color=GRID_COL, lw=0.5, alpha=0.7)
        ax.set_title(title, color=TEXT_FG, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Event Step (10-min)", color=MUTED_FG, fontsize=8)
        ax.set_ylabel(yl, color=MUTED_FG, fontsize=8)
        ax.tick_params(colors=MUTED_FG, labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_color(GRID_COL)
    axes[1].legend(loc="lower center", ncol=2, frameon=False, labelcolor=TEXT_FG, fontsize=7.5)
    fig.suptitle(
        f"{scenario_id} — Unsupervised 3-Pillar Sensor Reliability & Drift Diagnostics",
        color=TEXT_FG, fontsize=11.0, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_weather_wind_shift(
    weather_series: dict,
    *,
    scenario_id: str,
    figsize: tuple[float, float] = (11.5, 3.8),
) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, facecolor=DARK_BG)
    steps = weather_series["steps"]
    ws = weather_series["wind_speed"]
    wd = weather_series["wind_from_deg"]
    shifts = weather_series.get("shift_steps", [])
    outages = weather_series.get("outage_steps", [])

    for ax in (ax1, ax2):
        ax.set_facecolor(PANEL_BG)
        ax.grid(True, color=GRID_COL, lw=0.5, alpha=0.7)
        for s in shifts:
            ax.axvline(s, color=RED, ls="--", lw=1.3, alpha=0.85, label="Wind shift detected" if s == shifts[0] else None)
        for o in outages:
            ax.axvspan(o - 0.5, o + 0.5, color=GOLD, alpha=0.10)
        ax.tick_params(colors=MUTED_FG, labelsize=7.5)
        ax.set_xlabel("Simulation Step (10-min)", color=MUTED_FG, fontsize=8)
        for sp in ax.spines.values():
            sp.set_color(GRID_COL)

    ax1.plot(steps, wd, color=CYAN, lw=2.2, label="Filtered wind_from_deg")
    ax1.set_title(f"{scenario_id} — Wind Direction & Detected Shifts", color=TEXT_FG, fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Degrees (FROM)", color=MUTED_FG, fontsize=8)
    ax1.set_ylim(-5, 365)
    ax1.legend(loc="upper right", frameon=False, labelcolor=TEXT_FG, fontsize=7.5)

    ax2.plot(steps, ws, color=ACCENT, lw=2.2, label="Wind speed (m/s)")
    ax2.set_title(f"{scenario_id} — Wind Speed (shaded = station outage)", color=TEXT_FG, fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Speed (m/s)", color=MUTED_FG, fontsize=8)
    ax2.legend(loc="upper left", frameon=False, labelcolor=TEXT_FG, fontsize=7.5)

    fig.tight_layout()
    return fig


def plot_leaderboard_comparison(
    leaderboard: list[dict],
    *,
    figsize: tuple[float, float] = (11.5, 4.4),
) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, facecolor=DARK_BG)
    ordered = list(reversed(leaderboard))
    names = [r["method"] for r in ordered]
    briers = [r["avg_brier_4targets"] for r in ordered]
    aurocs = [r["avg_auroc_4targets"] for r in ordered]
    cols = [CYAN if "adaptive_pf" in n else (GOLD if "physics" in n else "#6e7681") for n in names]

    for ax, vals, title, xl in [
        (ax1, briers, "Avg Brier Score Across 4 Targets (lower = better)", "Brier Score"),
        (ax2, aurocs, "Avg AUROC Across 4 Targets (higher = better)", "AUROC"),
    ]:
        ax.set_facecolor(PANEL_BG)
        bars = ax.barh(names, vals, color=cols, height=0.62)
        ax.grid(True, axis="x", color=GRID_COL, lw=0.5, alpha=0.7)
        ax.set_title(title, color=TEXT_FG, fontsize=9.6, fontweight="bold")
        ax.set_xlabel(xl, color=MUTED_FG, fontsize=8)
        ax.tick_params(colors=TEXT_FG, labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_color(GRID_COL)
        span = max(vals) - min(vals) if len(vals) > 1 else 0.1
        for b, v in zip(bars, vals):
            ax.text(v + span * 0.02, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", color=TEXT_FG, fontsize=7.3)
        ax.set_xlim(0, max(vals) * 1.18)

    fig.tight_layout()
    return fig


def plot_calibration_curves(
    rel_bins: dict[str, list[dict]],
    *,
    figsize: tuple[float, float] = (8.2, 4.4),
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize, facecolor=DARK_BG)
    ax.set_facecolor(PANEL_BG)
    ax.plot([0, 1], [0, 1], "--", color=MUTED_FG, lw=1.2, label="Perfect calibration")
    tcols = {"burning_now": ACCENT, "affected_now": CYAN, "new_affected_3": GOLD, "new_affected_6": BLUE}
    for tk, bins in rel_bins.items():
        if not bins:
            continue
        ax.plot([b["mean_pred"] for b in bins], [b["empirical_rate"] for b in bins], "-o", lw=2.0, markersize=4.5, color=tcols.get(tk, "#fff"), label=tk)
    ax.grid(True, color=GRID_COL, lw=0.5, alpha=0.7)
    ax.set_title("CAL01 Reliability Diagrams — Adaptive Reliability-Aware Particle Filter", color=TEXT_FG, fontsize=10, fontweight="bold")
    ax.set_xlabel("Mean Predicted Probability", color=MUTED_FG, fontsize=8.5)
    ax.set_ylabel("Observed Empirical Rate", color=MUTED_FG, fontsize=8.5)
    ax.tick_params(colors=MUTED_FG, labelsize=8)
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT_FG, fontsize=8)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    fig.tight_layout()
    return fig


def plot_containment_bars(
    summary_by_policy: dict[str, dict],
    *,
    figsize: tuple[float, float] = (10.5, 4.0),
) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, facecolor=DARK_BG)
    pols = list(summary_by_policy.keys())
    burn = [summary_by_policy[p]["mean_burned_ha"] for p in pols]
    std = [summary_by_policy[p]["std_burned_ha"] for p in pols]
    act = [summary_by_policy[p]["mean_active_end"] for p in pols]
    colors = ["#6e7681", ACCENT, BLUE, CYAN]

    ax1.set_facecolor(PANEL_BG)
    b1 = ax1.bar(pols, burn, yerr=std, color=colors[:len(pols)], capsize=4, error_kw={"ecolor": TEXT_FG})
    ax1.set_title("Mean Final Burned Area (ha) — Partial Obs", color=TEXT_FG, fontsize=9.6, fontweight="bold")
    ax1.set_ylabel("Burned Area (ha)", color=MUTED_FG, fontsize=8)
    ax1.tick_params(axis="x", colors=TEXT_FG, labelsize=7.2, rotation=15)
    ax1.tick_params(axis="y", colors=MUTED_FG, labelsize=7.5)
    ax1.grid(True, axis="y", color=GRID_COL, lw=0.5, alpha=0.7)
    for bar, v, sd in zip(b1, burn, std):
        ax1.text(bar.get_x() + bar.get_width()/2, v + sd + max(burn) * 0.025, f"{v:.1f}", ha="center", va="bottom", color=TEXT_FG, fontsize=7.8, fontweight="bold")
    ax1.set_ylim(0, max(b + s for b, s in zip(burn, std)) * 1.15)

    ax2.set_facecolor(PANEL_BG)
    b2 = ax2.bar(pols, act, color=colors[:len(pols)])
    ax2.set_title("Mean Active Burning Cells Remaining", color=TEXT_FG, fontsize=9.6, fontweight="bold")
    ax2.set_ylabel("Active Cells", color=MUTED_FG, fontsize=8)
    ax2.tick_params(axis="x", colors=TEXT_FG, labelsize=7.2, rotation=15)
    ax2.tick_params(axis="y", colors=MUTED_FG, labelsize=7.5)
    ax2.grid(True, axis="y", color=GRID_COL, lw=0.5, alpha=0.7)
    for bar, v in zip(b2, act):
        ax2.text(bar.get_x() + bar.get_width()/2, v + max(act) * 0.025, f"{v:.1f}", ha="center", va="bottom", color=TEXT_FG, fontsize=7.8, fontweight="bold")
    ax2.set_ylim(0, max(act) * 1.15)

    for ax in (ax1, ax2):
        for sp in ax.spines.values():
            sp.set_color(GRID_COL)
    fig.tight_layout()
    return fig


def plot_replay_frame(
    fire_state: np.ndarray,
    units: list[dict],
    *,
    title: str,
    wind_from_deg: float,
    wind_speed_mps: float,
    figsize: tuple[float, float] = (5.4, 5.2),
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize, facecolor=DARK_BG)
    ax.set_facecolor(PANEL_BG)
    ax.imshow(fire_state, cmap=STATE_CMAP, norm=STATE_NORM, interpolation="nearest")
    for u in units:
        r, c = u["pos"]
        ax.scatter([c], [r], s=75, c=GOLD, edgecolors=DARK_BG, marker="D", linewidths=1.1, zorder=6)
        ax.text(c + 1.0, r - 0.8, u["unit_id"], color=TEXT_FG, fontsize=6.5, fontweight="bold", zorder=7)
    wt_rad = np.deg2rad((wind_from_deg + 180.0) % 360.0)
    w_dr, w_dc = np.cos(wt_rad), np.sin(wt_rad)
    ax.annotate("", xy=(8 + w_dc * 6, 8 + w_dr * 6), xytext=(8, 8), arrowprops=dict(arrowstyle="->", color=CYAN, lw=2.2))
    ax.text(2, 16, f"{wind_speed_mps:.1f} m/s", color=TEXT_FG, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.2", fc=DARK_BG, ec=CYAN))
    ax.set_title(title, color=TEXT_FG, fontsize=9.8, fontweight="bold")
    ax.tick_params(colors=MUTED_FG, labelsize=7)
    handles = [
        Patch(fc=STATE_COLORS[0], label="Unburned"),
        Patch(fc=STATE_COLORS[1], label="Burning"),
        Patch(fc=STATE_COLORS[2], label="Burned out"),
        Patch(fc=STATE_COLORS[3], label="Contained"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, labelcolor=TEXT_FG, fontsize=7)
    fig.tight_layout()
    return fig
