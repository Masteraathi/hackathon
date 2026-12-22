"""Physics-informed Cellular Automata wildfire propagation kernel.

Vectorized 8-neighbor (Moore) transition combining:
- Fuel load factor
- Fuel moisture damping (plus rainfall wetting)
- Alexandridis-style directional wind coupling
- Directional terrain slope coupling (upslope accelerates, downslope slows)
- Atmospheric temperature & relative humidity dryness scaling
- Diagonal distance attenuation
- Retardant / suppression attenuation & fireline barriers
- Optional wind-driven short-range ember spotting

All stochastic draws come exclusively from the caller-supplied numpy Generator.
"""

from __future__ import annotations

import math

import numpy as np

from fireline.core.grid import GridSpec
from fireline.data.schemas import CellState, ScenarioBundle, WeatherStep
from fireline.simulation.params import CAParameters
from fireline.simulation.state import WildfireState

# 8-neighbor offsets (dr, dc) describing direction from BURNING source -> UNBURNED target.
_NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


class PhysicsCAKernel:
    """Deterministic/seeded vectorized CA kernel for 64x64 / 100m / 10min steps."""

    def __init__(
        self,
        params: CAParameters | None = None,
        grid_spec: GridSpec | None = None,
    ) -> None:
        self.params = params or CAParameters()
        self.grid_spec = grid_spec or GridSpec()

    def weather_dryness_factor(self, weather: WeatherStep) -> float:
        """Scalar atmospheric multiplier combining temperature, humidity, and rainfall."""
        p = self.params
        f_temp = math.exp(p.temp_coeff * (weather.temperature_c - p.temp_ref_c))
        f_hum = math.exp(p.humidity_coeff * (p.humidity_ref_pct - weather.humidity_pct))
        f_rain = math.exp(-p.rain_damping_coeff * weather.rainfall_mm)
        return float(np.clip(f_temp * f_hum * f_rain, 0.05, 3.0))

    def compute_ignition_probability_map(
        self,
        state: WildfireState,
        scenario: ScenarioBundle,
        weather: WeatherStep,
    ) -> np.ndarray:
        """Return exact per-cell ignition probability from currently burning neighbors."""
        p = self.params
        rows, cols = self.grid_spec.shape
        burnable = (state.fire_state == CellState.UNBURNED) & (scenario.fuel_load > 0.0)
        if not burnable.any() or not (state.fire_state == CellState.BURNING).any():
            return np.zeros((rows, cols), dtype=np.float64)

        w_dr, w_dc = weather.wind_toward_rc
        w_spd = weather.wind_speed_mps
        f_weather = self.weather_dryness_factor(weather)
        f_fuel = np.power(np.clip(scenario.fuel_load, 0.0, 1.0), p.fuel_exponent)
        f_moist = np.exp(-p.moisture_coeff * np.clip(state.moisture.astype(np.float64), 0.0, 1.0))
        f_ret = np.exp(-p.retardant_suppression_coeff * np.clip(state.retardant.astype(np.float64), 0.0, 1.0))
        cell_base = p.p_base * f_fuel * f_moist * f_weather * f_ret

        # Track P(not ignited by any burning neighbor) = prod_k (1 - p_k).
        prob_no_ignite = np.ones((rows, cols), dtype=np.float64)
        burning = state.fire_state == CellState.BURNING
        intensity = state.intensity.astype(np.float64)
        elev = scenario.elevation_m

        for dr, dc in _NEIGHBOR_OFFSETS:
            # Source index shifted by (-dr, -dc) lands on target (r, c).
            src_r0 = max(0, -dr)
            src_r1 = rows - max(0, dr)
            src_c0 = max(0, -dc)
            src_c1 = cols - max(0, dc)

            dst_r0 = max(0, dr)
            dst_r1 = rows - max(0, -dr)
            dst_c0 = max(0, dc)
            dst_c1 = cols - max(0, -dc)

            src_burn = burning[src_r0:src_r1, src_c0:src_c1]
            if not src_burn.any():
                continue

            step_len = math.hypot(dr, dc)
            dist_factor = p.diagonal_distance_factor if step_len > 1.0 else 1.0
            step_dist_m = self.grid_spec.cell_size_m * step_len

            # Unit direction vector from source to target.
            d_dr, d_dc = dr / step_len, dc / step_len
            cos_theta = float(np.clip(w_dr * d_dr + w_dc * d_dc, -1.0, 1.0))
            f_wind = math.exp(p.wind_c1 * w_spd) * math.exp(p.wind_c2 * w_spd * (cos_theta - 1.0))

            # Directional slope rise/run from source to target.
            elev_diff = elev[dst_r0:dst_r1, dst_c0:dst_c1] - elev[src_r0:src_r1, src_c0:src_c1]
            slope_tan = np.clip(elev_diff / step_dist_m, -1.0, 1.0)
            f_slope = np.exp(p.slope_coeff * slope_tan)

            src_int = np.clip(intensity[src_r0:src_r1, src_c0:src_c1], 0.25, 1.25)
            p_edge = cell_base[dst_r0:dst_r1, dst_c0:dst_c1] * f_wind * f_slope * src_int * dist_factor
            p_edge = np.clip(p_edge, 0.0, p.p_max)

            active = src_burn & burnable[dst_r0:dst_r1, dst_c0:dst_c1]
            prob_no_ignite[dst_r0:dst_r1, dst_c0:dst_c1] = np.where(
                active,
                prob_no_ignite[dst_r0:dst_r1, dst_c0:dst_c1] * (1.0 - p_edge),
                prob_no_ignite[dst_r0:dst_r1, dst_c0:dst_c1],
            )

        prob = np.where(burnable, 1.0 - prob_no_ignite, 0.0)
        return np.clip(prob, 0.0, p.p_max)

    def step(
        self,
        state: WildfireState,
        scenario: ScenarioBundle,
        weather: WeatherStep,
        rng: np.random.Generator,
        *,
        suppression_extinguish_mask: np.ndarray | None = None,
        suppression_fireline_mask: np.ndarray | None = None,
        suppression_retardant_delta: np.ndarray | None = None,
    ) -> WildfireState:
        """Advance wildfire state by one 10-minute interval."""
        p = self.params
        next_state = state.fire_state.copy()
        next_rem = state.burn_steps_remaining.copy()
        next_int = state.intensity.copy()
        next_moist = state.moisture.copy()
        next_ret = np.clip(state.retardant - p.retardant_decay_per_step, 0.0, 1.0).astype(np.float32)

        # Apply agent suppression deltas before spread evaluation.
        if suppression_retardant_delta is not None:
            next_ret = np.clip(next_ret + suppression_retardant_delta, 0.0, 1.0).astype(np.float32)

        if suppression_fireline_mask is not None:
            can_cut = suppression_fireline_mask & (next_state == CellState.UNBURNED)
            next_state[can_cut] = CellState.CONTAINED
            next_int[can_cut] = 0.0
            next_rem[can_cut] = 0

        if suppression_extinguish_mask is not None:
            can_ext = suppression_extinguish_mask & (next_state == CellState.BURNING)
            next_state[can_ext] = CellState.CONTAINED
            next_int[can_ext] = 0.0
            next_rem[can_ext] = 0

        # Update fuel moisture with rainfall wetting & slow drying in warm low-RH air.
        if weather.rainfall_mm > 0.0:
            next_moist = np.clip(
                next_moist + p.rain_moisture_gain * weather.rainfall_mm, 0.05, 0.95
            ).astype(np.float32)
        elif weather.humidity_pct < 35.0 and weather.temperature_c > 25.0:
            next_moist = np.clip(next_moist - 0.004, 0.05, 0.95).astype(np.float32)

        pre_step_state = WildfireState(
            step_index=state.step_index,
            elapsed_minutes=state.elapsed_minutes,
            fire_state=next_state,
            burn_steps_remaining=next_rem,
            intensity=next_int,
            moisture=next_moist,
            retardant=next_ret,
        )

        # Evaluate neighbor ignition probabilities on post-suppression state.
        ignite_prob = self.compute_ignition_probability_map(pre_step_state, scenario, weather)
        draws = rng.random(self.grid_spec.shape)
        new_ignitions = (next_state == CellState.UNBURNED) & (draws < ignite_prob)

        # Optional short-range wind-driven spotting during high wind gusts.
        if weather.wind_speed_mps >= p.spotting_wind_threshold_mps and (next_state == CellState.BURNING).any():
            burning_pts = np.argwhere(next_state == CellState.BURNING)
            w_dr, w_dc = weather.wind_toward_rc
            n_checks = min(len(burning_pts), 24)
            spot_draws = rng.random(n_checks)
            for idx in range(n_checks):
                if spot_draws[idx] < p.spotting_base_prob:
                    sr, sc = int(burning_pts[idx, 0]), int(burning_pts[idx, 1])
                    hop = int(rng.integers(2, 5))
                    tr = int(round(sr + w_dr * hop + rng.integers(-1, 2)))
                    tc = int(round(sc + w_dc * hop + rng.integers(-1, 2)))
                    if (
                        self.grid_spec.in_bounds(tr, tc)
                        and next_state[tr, tc] == CellState.UNBURNED
                        and next_ret[tr, tc] < 0.35
                    ):
                        new_ignitions[tr, tc] = True

        # Progress existing burning cells toward BURNED_OUT.
        was_burning = next_state == CellState.BURNING
        next_rem[was_burning] -= 1
        # Intensity peaks early and decays as fuel burns out.
        frac_left = np.clip(next_rem[was_burning] / max(1.0, float(p.burn_duration_steps)), 0.0, 1.0)
        next_int[was_burning] = np.clip(0.35 + 0.65 * frac_left, 0.2, 1.0).astype(np.float32)

        burned_out = was_burning & (next_rem <= 0)
        next_state[burned_out] = CellState.BURNED_OUT
        next_int[burned_out] = 0.0
        next_rem[burned_out] = 0

        # Activate newly ignited cells.
        next_state[new_ignitions] = CellState.BURNING
        next_rem[new_ignitions] = p.burn_duration_steps
        new_int = np.clip(
            0.45 + 0.55 * scenario.fuel_load[new_ignitions] * (1.0 - 0.5 * next_moist[new_ignitions]),
            0.3,
            1.0,
        )
        next_int[new_ignitions] = new_int.astype(np.float32)

        step_idx = state.step_index + 1
        return WildfireState(
            step_index=step_idx,
            elapsed_minutes=self.grid_spec.step_to_minutes(step_idx),
            fire_state=next_state,
            burn_steps_remaining=next_rem,
            intensity=next_int,
            moisture=next_moist,
            retardant=next_ret,
        )
