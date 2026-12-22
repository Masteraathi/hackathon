"""100% offline 3D WebGL terrain & wildfire tactical view using pydeck (map_style=None).

Uses zero external tile servers, zero Mapbox tokens, and zero internet calls.
When real WGS84 ``bbox_wgs84`` metadata exists (Copernicus DEM Nilgiris sites),
projects columns directly onto true latitude/longitude coordinates; otherwise
projects onto a centered local metric frame matching 100 m cell spacing.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pydeck as pdk

from fireline.data.schemas import CellState, ScenarioBundle


def _cell_coords_df(bundle: ScenarioBundle) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return (lat_grid, lon_grid, center_lat, center_lon) for 3D extrusion."""
    bbox = bundle.metadata.get("bbox_wgs84") if isinstance(bundle.metadata, dict) else None
    rows, cols = bundle.elevation_m.shape
    if isinstance(bbox, dict) and {"lat_min", "lat_max", "lon_min", "lon_max"} <= set(bbox.keys()):
        lats = np.linspace(float(bbox["lat_max"]), float(bbox["lat_min"]), rows)
        lons = np.linspace(float(bbox["lon_min"]), float(bbox["lon_max"]), cols)
        lat_g, lon_g = np.meshgrid(lats, lons, indexing="ij")
        return lat_g, lon_g, float(bbox["center_lat"]), float(bbox["center_lon"])

    # Local synthetic frame centered at (0, 0) using exact 100 m spacing.
    c_lat, c_lon = 11.45, 76.65
    m_lat, m_lon = 111132.92, 111412.84 * math.cos(math.radians(c_lat))
    half_r, half_c = (rows - 1) / 2.0, (cols - 1) / 2.0
    lats = c_lat + (half_r - np.arange(rows)) * (100.0 / m_lat)
    lons = c_lon + (np.arange(cols) - half_c) * (100.0 / m_lon)
    lat_g, lon_g = np.meshgrid(lats, lons, indexing="ij")
    return lat_g, lon_g, c_lat, c_lon


def build_3d_terrain_deck(
    fire_state: np.ndarray,
    bundle: ScenarioBundle,
    *,
    risk_map: np.ndarray | None = None,
    layer_mode: str = "Fire state",
    pitch: int = 52,
) -> pdk.Deck:
    """Build an interactive rotatable 3D pydeck Deck (strictly offline, map_style=None)."""
    lat_g, lon_g, c_lat, c_lon = _cell_coords_df(bundle)
    elev = bundle.elevation_m
    e_min = float(elev.min())
    e_rel = np.maximum(0.0, elev - e_min)

    rows, cols = fire_state.shape
    colors = np.zeros((rows, cols, 3), dtype=np.uint8)
    state_labels = np.empty((rows, cols), dtype=object)

    if layer_mode == "ML ignition risk" and risk_map is not None:
        r_norm = np.clip(risk_map, 0.0, 1.0)
        colors[:, :, 0] = np.clip(35 + 220 * r_norm, 0, 255).astype(np.uint8)
        colors[:, :, 1] = np.clip(55 + 140 * r_norm * (1.0 - r_norm) * 2.5, 0, 255).astype(np.uint8)
        colors[:, :, 2] = np.clip(75 + 160 * (1.0 - r_norm), 0, 255).astype(np.uint8)
        state_labels[:] = "Risk"
    else:
        palette = {
            int(CellState.UNBURNED): (34, 78, 58, "Unburned"),
            int(CellState.BURNING): (255, 90, 31, "BURNING"),
            int(CellState.BURNED_OUT): (52, 46, 44, "Burned out"),
            int(CellState.CONTAINED): (46, 196, 182, "Contained / line"),
            int(CellState.NON_BURNABLE): (68, 98, 128, "Water / rock"),
        }
        for code, (rr, gg, bb, lbl) in palette.items():
            m = fire_state == code
            colors[m, 0] = rr
            colors[m, 1] = gg
            colors[m, 2] = bb
            state_labels[m] = lbl

        # Highlight high-value unburned assets in warm gold beacon tint.
        asset_hi = (bundle.asset_priority >= 0.35) & (fire_state == CellState.UNBURNED)
        colors[asset_hi] = (255, 209, 102)
        state_labels[asset_hi] = "Priority asset"

    # Down-boost burning columns slightly for dramatic flame silhouette above terrain.
    height_m = e_rel * 1.45 + np.where(fire_state == CellState.BURNING, 180.0, 0.0)
    risk_flat = np.round(risk_map.reshape(-1), 3) if risk_map is not None else np.zeros(rows * cols)

    rr_idx, cc_idx = np.indices((rows, cols))
    df = pd.DataFrame(
        {
            "lat": lat_g.reshape(-1),
            "lon": lon_g.reshape(-1),
            "elev_m": np.round(elev.reshape(-1), 1),
            "height_m": np.round(height_m.reshape(-1), 1),
            "r": colors[:, :, 0].reshape(-1).astype(int),
            "g": colors[:, :, 1].reshape(-1).astype(int),
            "b": colors[:, :, 2].reshape(-1).astype(int),
            "row": rr_idx.reshape(-1),
            "col": cc_idx.reshape(-1),
            "status": state_labels.reshape(-1),
            "risk": risk_flat,
        }
    )

    col_layer = pdk.Layer(
        "ColumnLayer",
        data=df,
        get_position=["lon", "lat"],
        get_elevation="height_m",
        elevation_scale=1.0,
        radius=52,
        get_fill_color=["r", "g", "b", 235],
        pickable=True,
        auto_highlight=True,
        extruded=True,
    )

    # Depot beacons (white tall markers).
    depot_rows = []
    for dr, dc in bundle.depots:
        depot_rows.append(
            {
                "lat": float(lat_g[dr, dc]),
                "lon": float(lon_g[dr, dc]),
                "height_m": float(e_rel[dr, dc] * 1.45 + 320.0),
                "label": f"Depot ({dr},{dc})",
            }
        )
    depot_layer = pdk.Layer(
        "ColumnLayer",
        data=pd.DataFrame(depot_rows),
        get_position=["lon", "lat"],
        get_elevation="height_m",
        radius=70,
        get_fill_color=[240, 244, 248, 255],
        pickable=True,
        extruded=True,
    )

    view = pdk.ViewState(
        latitude=c_lat,
        longitude=c_lon,
        zoom=12.2,
        pitch=pitch,
        bearing=-24,
    )
    return pdk.Deck(
        layers=[col_layer, depot_layer],
        initial_view_state=view,
        map_provider=None,  # Prevent default Carto basemap injection.
        map_style=None,  # Strictly offline — zero external map tile calls.
        tooltip={
            "html": "<b>{status}</b><br/>Cell ({row}, {col})<br/>Elevation: {elev_m} m<br/>Ignition risk: {risk}",
            "style": {"backgroundColor": "#18212b", "color": "#f0f4f8", "fontSize": "12px"},
        },
    )
