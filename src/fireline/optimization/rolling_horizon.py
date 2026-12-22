"""2-step Rolling-Horizon Lookahead (MPC-style) + Hungarian + A* planner.

Improves on single-step myopic scoring by forecasting expected fire-front
propagation over the next H=2 intervals (20 minutes) using the calibrated
risk model and directional wind/fuel/asset exposure, then targeting
high-leverage chokepoints whose suppression prevents the largest expected
downstream asset & burn loss.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import convolve

from fireline.agents.coordinator import compute_safe_path, nearest_depot
from fireline.agents.types import UnitCommand, UnitState
from fireline.core.grid import GridSpec
from fireline.data.schemas import CellState, ScenarioBundle
from fireline.optimization.hungarian import solve_hungarian_assignment
from fireline.simulation.state import WildfireState

_SPREAD_KERNEL = np.array(
    [
        [0.707, 1.0, 0.707],
        [1.0, 0.0, 1.0],
        [0.707, 1.0, 0.707],
    ],
    dtype=np.float64,
)


def _move_along(path: tuple[tuple[int, int], ...], max_steps: int) -> tuple[tuple[int, int], ...]:
    if not path:
        return ()
    return path[: max_steps + 1]


def _build_directional_kernel(w_dr: float, w_dc: float) -> np.ndarray:
    """Build 3x3 wind-biased forward diffusion kernel pointing downwind."""
    k = np.zeros((3, 3), dtype=np.float64)
    for ir in range(3):
        for ic in range(3):
            dr, dc = ir - 1, ic - 1
            if dr == 0 and dc == 0:
                continue
            step_len = math.hypot(dr, dc)
            cos_w = (w_dr * dr + w_dc * dc) / step_len
            # Stronger weight downwind; inverse-distance scaled.
            k[ir, ic] = (1.0 / step_len) * math.exp(1.1 * cos_w)
    total = k.sum()
    return k / total if total > 0 else _SPREAD_KERNEL / _SPREAD_KERNEL.sum()


def _lookahead_expected_loss_map(
    state: WildfireState,
    scenario: ScenarioBundle,
    weather_idx: int,
    ml_risk_map: np.ndarray | None,
    *,
    horizon_steps: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate expected burn probability H steps forward to locate chokepoints."""
    w = scenario.weather[min(weather_idx, len(scenario.weather) - 1)]
    w_dr, w_dc = w.wind_toward_rc
    # convolve flips the kernel; flip explicitly so flow moves TOWARD wind.
    fwd_kernel = _build_directional_kernel(w_dr, w_dc)[::-1, ::-1]
    burnable = (state.fire_state == CellState.UNBURNED).astype(np.float64)
    dry_fuel = np.clip(scenario.fuel_load * (1.0 - state.moisture.astype(np.float64)), 0.0, 1.0)
    ret_damp = np.exp(-2.8 * np.clip(state.retardant.astype(np.float64), 0.0, 1.0))

    # t=0 burning + t=1 calibrated ML ignition forecast.
    p_cur = (state.fire_state == CellState.BURNING).astype(np.float64)
    p_next = np.clip(ml_risk_map, 0.0, 1.0) if ml_risk_map is not None else np.zeros_like(p_cur)
    accum = p_cur.copy()

    # Roll expected burn wave forward H steps with weather-biased susceptibility.
    wave = np.maximum(p_cur, p_next)
    for h in range(1, horizon_steps + 1):
        w_h = scenario.weather[min(weather_idx + h, len(scenario.weather) - 1)]
        w_gain = np.clip(0.55 + 0.08 * w_h.wind_speed_mps, 0.5, 1.5)
        spread = convolve(wave, fwd_kernel, mode="constant", cval=0.0)
        p_h = np.clip(spread * dry_fuel * ret_damp * w_gain, 0.0, 1.0) * burnable
        accum += (0.85 ** h) * p_h
        wave = np.maximum(wave * 0.65, p_h)

    # Value of each cell = protected future loss weighted by asset priority.
    cell_value = 1.0 + 4.0 * scenario.asset_priority
    # Backward-pull expected downstream damage onto the cell that triggers it.
    back_kernel = _build_directional_kernel(w_dr, w_dc)
    downstream_loss = convolve(accum * cell_value, back_kernel, mode="constant", cval=0.0)
    return accum, downstream_loss


class RollingHorizonMPCPlanner:
    """2-step lookahead chokepoint planner using calibrated ML + Hungarian + A*."""

    def __init__(self, *, horizon_steps: int = 2, name: str = "rolling_horizon_mpc") -> None:
        self.horizon_steps = horizon_steps
        self.name = name

    def plan_step(
        self,
        unit_states: tuple[UnitState, ...],
        state: WildfireState,
        scenario: ScenarioBundle,
        *,
        ml_risk_map: np.ndarray | None = None,
        grid_spec: GridSpec | None = None,
    ) -> dict[str, UnitCommand]:
        grid = grid_spec or GridSpec()
        commands: dict[str, UnitCommand] = {}
        available: list[UnitState] = []

        for u in unit_states:
            spec = u.spec
            if u.cooldown_left > 0:
                commands[spec.unit_id] = UnitCommand(spec.unit_id, None, "WAIT", (u.position,))
                continue
            if u.capacity_left <= 0:
                depot = nearest_depot(u.position, scenario.depots)
                full_path, ok = compute_safe_path(spec, u.position, depot, scenario, state, grid)
                step_path = _move_along(full_path, spec.speed_cells_per_step) if ok else (u.position,)
                commands[spec.unit_id] = UnitCommand(spec.unit_id, depot, "REFILL", step_path)
                continue
            available.append(u)

        if not available:
            return commands

        burning_pts = np.argwhere(state.fire_state == CellState.BURNING)
        if len(burning_pts) == 0:
            return {
                **commands,
                **{u.spec.unit_id: UnitCommand(u.spec.unit_id, None, "WAIT", (u.position,)) for u in available},
            }

        _, downstream_loss = _lookahead_expected_loss_map(
            state,
            scenario,
            state.step_index,
            ml_risk_map,
            horizon_steps=self.horizon_steps,
        )
        max_dl = max(1e-6, float(downstream_loss.max()))
        dl_norm = downstream_loss / max_dl
        max_dist_asset = max(100.0, float(scenario.dist_to_asset_m.max()))
        asset_prox = 1.0 - np.clip(scenario.dist_to_asset_m / max_dist_asset, 0.0, 1.0)

        w = scenario.weather[min(state.step_index, len(scenario.weather) - 1)]
        w_dr, w_dc = w.wind_toward_rc
        cy = float(burning_pts[:, 0].mean())
        cx = float(burning_pts[:, 1].mean())

        scored: list[tuple[float, int, int, str]] = []
        for r, c in burning_pts:
            ri, ci = int(r), int(c)
            dy, dx = ri - cy, ci - cx
            norm = math.hypot(dy, dx)
            head_align = ((w_dr * dy + w_dc * dx) / norm) if norm > 1e-6 else 0.0
            score = (
                2.2 * float(dl_norm[ri, ci])
                + 1.3 * float(state.intensity[ri, ci])
                + 1.1 * float(scenario.fuel_load[ri, ci])
                + 1.5 * float(asset_prox[ri, ci])
                + 2.2 * float(scenario.asset_priority[ri, ci])
                + 1.0 * max(0.0, head_align)
            )
            scored.append((score, ri, ci, "BURNING"))

        if ml_risk_map is not None:
            frontier_pts = np.argwhere((state.fire_state == CellState.UNBURNED) & (ml_risk_map >= 0.16))
            for r, c in frontier_pts:
                ri, ci = int(r), int(c)
                p_risk = float(ml_risk_map[ri, ci])
                score = (
                    2.9 * float(dl_norm[ri, ci])
                    + 2.4 * p_risk
                    + 1.5 * float(asset_prox[ri, ci])
                    + 2.5 * float(scenario.asset_priority[ri, ci])
                )
                scored.append((score, ri, ci, "FRONTIER"))

        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        candidates: list[tuple[int, int, str, float]] = []
        for score, ri, ci, kind in scored:
            if len(candidates) >= 28:
                break
            if any((ri - cr) ** 2 + (ci - cc) ** 2 < 4 for cr, cc, _, _ in candidates):
                continue
            candidates.append((ri, ci, kind, score))
        if not candidates and scored:
            s0, r0, c0, k0 = scored[0]
            candidates.append((r0, c0, k0, s0))

        n_u, n_c = len(available), len(candidates)
        utility = np.full((n_u, n_c), -math.inf, dtype=np.float64)
        mask = np.zeros((n_u, n_c), dtype=bool)
        for ui, u in enumerate(available):
            spec = u.spec
            for ci, (tr, tc, kind, base_score) in enumerate(candidates):
                if spec.kind == "ENGINE":
                    role_bonus = 0.90 if kind == "BURNING" else -0.45
                elif spec.kind == "HOTSHOT":
                    role_bonus = 1.15 if kind == "FRONTIER" else 0.45
                else:
                    role_bonus = 1.35 if kind == "FRONTIER" else 0.95
                dist = max(abs(u.position[0] - tr), abs(u.position[1] - tc))
                eta_steps = dist / max(1.0, float(spec.speed_cells_per_step))
                utility[ui, ci] = base_score + role_bonus - 0.55 * eta_steps
                mask[ui, ci] = True

        assignment = solve_hungarian_assignment(utility, feasibility_mask=mask, maximize=True, allow_partial=True)
        assigned_units: set[int] = set()
        for ui, ci in assignment.pairs:
            u = available[ui]
            spec = u.spec
            tr, tc, _, _ = candidates[ci]
            target = (tr, tc)
            full_path, ok = compute_safe_path(spec, u.position, target, scenario, state, grid)
            if not ok:
                commands[spec.unit_id] = UnitCommand(spec.unit_id, None, "WAIT", (u.position,))
                continue
            step_path = _move_along(full_path, spec.speed_cells_per_step)
            new_pos = step_path[-1]
            cheb = max(abs(new_pos[0] - tr), abs(new_pos[1] - tc))
            in_range = (cheb == 0) if spec.is_aerial else (cheb <= 1)
            action = "SUPPRESS" if in_range else "WAIT"
            commands[spec.unit_id] = UnitCommand(spec.unit_id, target, action, step_path)
            assigned_units.add(ui)

        for ui, u in enumerate(available):
            if ui not in assigned_units and u.spec.unit_id not in commands:
                commands[u.spec.unit_id] = UnitCommand(u.spec.unit_id, None, "WAIT", (u.position,))
        return commands
