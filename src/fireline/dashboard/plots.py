"""Tactical 64x64 grid rendering helpers (matplotlib dark theme, offline)."""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from fireline.data.schemas import CellState, ScenarioBundle, WeatherStep

# High-contrast tactical palette matching CellState enum indices 0..4.
_STATE_COLORS = [
    "#1b3a2f",  # 0: UNBURNED (dark forest)
    "#ff5a1f",  # 1: BURNING (vivid flame orange)
    "#2a2623",  # 2: BURNED_OUT (charcoal ash)
    "#2ec4b6",  # 3: CONTAINED / FIRELINE (tactical cyan)
    "#354f69",  # 4: NON_BURNABLE (slate water/rock)
]
_STATE_CMAP = mcolors.ListedColormap(_STATE_COLORS)
_STATE_NORM = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], _STATE_CMAP.N)


def render_fire_state_figure(
    fire_state: np.ndarray,
    scenario: ScenarioBundle,
    *,
    title: str,
    weather: WeatherStep | None = None,
    unit_positions: list[tuple[str, str, int, int]] | None = None,
    show_assets: bool = True,
    show_legend: bool = True,
    figsize: tuple[float, float] = (5.4, 5.2),
) -> plt.Figure:
    """Render crisp 64x64 tactical fire-state map with depots, assets, wind, and units."""
    fig, ax = plt.subplots(figsize=figsize, facecolor="#0f1419")
    ax.set_facecolor("#0f1419")
    ax.imshow(fire_state, cmap=_STATE_CMAP, norm=_STATE_NORM, interpolation="nearest")

    # Subtle road network overlay.
    road_pts = np.argwhere(scenario.road_mask)
    if len(road_pts):
        ax.scatter(road_pts[:, 1], road_pts[:, 0], s=1.8, c="#a8b2c1", alpha=0.38, marker="s")

    # High-value asset contour overlay.
    if show_assets and (scenario.asset_priority >= 0.25).any():
        ax.contour(
            scenario.asset_priority,
            levels=[0.3, 0.7],
            colors=["#ffd166", "#ffe8a3"],
            linewidths=[1.0, 1.3],
            alpha=0.9,
        )

    # Depots.
    for dr, dc in scenario.depots:
        ax.scatter([dc], [dr], s=75, c="#ffffff", edgecolors="#0f1419", marker="s", linewidths=1.2, zorder=6)

    # Live units if supplied.
    if unit_positions:
        kind_style = {
            "ENGINE": ("#4cc9f0", "o", 55),
            "HOTSHOT": ("#a8e05f", "^", 62),
            "AIRTANKER": ("#ffd166", "D", 58),
        }
        for _uid, kind, ur, uc in unit_positions:
            color, marker, size = kind_style.get(kind, ("#ffffff", "o", 50))
            ax.scatter([uc], [ur], s=size, c=color, edgecolors="#0f1419", marker=marker, linewidths=1.0, zorder=7)

    # Wind direction arrow (shows direction wind blows TOWARD).
    if weather is not None:
        w_dr, w_dc = weather.wind_toward_rc
        ax.annotate(
            "",
            xy=(8 + w_dc * 6.0, 8 + w_dr * 6.0),
            xytext=(8, 8),
            arrowprops=dict(arrowstyle="->", color="#72efdd", lw=2.2),
            zorder=8,
        )
        ax.text(
            2,
            16,
            f"Wind {weather.wind_speed_mps:.1f} m/s",
            color="#d8f3dc",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#18212b", edgecolor="#2ec4b6", alpha=0.85),
        )

    ax.set_title(title, color="#f0f4f8", fontsize=10.5, pad=8)
    ax.set_xlabel("Column (×100 m)", color="#b0bec5", fontsize=8.5)
    ax.set_ylabel("Row (×100 m)", color="#b0bec5", fontsize=8.5)
    ax.tick_params(colors="#8fa3b0", labelsize=7.5)

    if show_legend:
        handles = [
            Patch(facecolor=_STATE_COLORS[CellState.UNBURNED], label="Unburned"),
            Patch(facecolor=_STATE_COLORS[CellState.BURNING], label="Burning"),
            Patch(facecolor=_STATE_COLORS[CellState.BURNED_OUT], label="Burned out"),
            Patch(facecolor=_STATE_COLORS[CellState.CONTAINED], label="Contained / line"),
            Patch(facecolor=_STATE_COLORS[CellState.NON_BURNABLE], label="Water / rock"),
        ]
        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=3,
            frameon=False,
            labelcolor="#cfd8dc",
            fontsize=7.3,
        )

    fig.tight_layout()
    return fig


def render_scalar_layer_figure(
    layer: np.ndarray,
    scenario: ScenarioBundle,
    *,
    title: str,
    cmap: str = "inferno",
    vmin: float | None = None,
    vmax: float | None = None,
    cbar_label: str = "",
    figsize: tuple[float, float] = (5.4, 5.2),
) -> plt.Figure:
    """Render continuous 64x64 risk, retardant, terrain, fuel, or moisture heatmap."""
    fig, ax = plt.subplots(figsize=figsize, facecolor="#0f1419")
    ax.set_facecolor("#0f1419")
    im = ax.imshow(layer, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    if (scenario.asset_priority >= 0.25).any():
        ax.contour(scenario.asset_priority, levels=[0.35], colors=["#ffd166"], linewidths=0.9, alpha=0.8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(cbar_label, color="#cfd8dc", fontsize=8.5)
    cbar.ax.tick_params(colors="#8fa3b0", labelsize=7.5)
    ax.set_title(title, color="#f0f4f8", fontsize=10.5, pad=8)
    ax.set_xlabel("Column (×100 m)", color="#b0bec5", fontsize=8.5)
    ax.set_ylabel("Row (×100 m)", color="#b0bec5", fontsize=8.5)
    ax.tick_params(colors="#8fa3b0", labelsize=7.5)
    fig.tight_layout()
    return fig
