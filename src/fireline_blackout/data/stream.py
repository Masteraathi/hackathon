"""Strictly causal packet stream gate enforcing zero future leakage.

Mission rule (PS1_THE_BLACKOUT_Participant_Release.pdf):
    At each checkpoint ``cutoff_step``, ONLY packets with
    ``available_step <= cutoff_step`` may be used.
    ``event_step`` is measurement time; ``available_step`` is arrival time.

Every downstream inference, trust-estimation, and weather-filtering module MUST
receive a ``CausalPacketSlice`` minted by ``CausalPacketGate.slice_at(...)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from fireline_blackout.core.security import LeakageViolationError, canonical_sha256


@dataclass(frozen=True)
class CausalPacketSlice:
    """Immutable, leakage-audited packet snapshot visible at ``cutoff_step``."""

    scenario_id: str
    cutoff_step: int
    thermal: pd.DataFrame
    weather: pd.DataFrame
    n_thermal_total_available: int
    n_thermal_valid_available: int
    n_thermal_future_blocked: int
    n_weather_available: int
    n_weather_future_blocked: int
    audit_digest: str

    def assert_no_leakage(self) -> None:
        """Runtime invariant check guaranteeing zero future packets leaked."""
        if len(self.thermal):
            max_av_t = int(self.thermal["available_step"].max())
            max_ev_t = int(self.thermal["event_step"].max())
            if max_av_t > self.cutoff_step:
                raise LeakageViolationError(
                    f"Thermal future-arrival leak in {self.scenario_id}@{self.cutoff_step}: "
                    f"max available_step={max_av_t}"
                )
            if max_ev_t > self.cutoff_step:
                raise LeakageViolationError(
                    f"Thermal future-event leak in {self.scenario_id}@{self.cutoff_step}: "
                    f"max event_step={max_ev_t}"
                )
        if len(self.weather):
            max_av_w = int(self.weather["available_step"].max())
            max_ev_w = int(self.weather["event_step"].max())
            if max_av_w > self.cutoff_step:
                raise LeakageViolationError(
                    f"Weather future-arrival leak in {self.scenario_id}@{self.cutoff_step}: "
                    f"max available_step={max_av_w}"
                )
            if max_ev_w > self.cutoff_step:
                raise LeakageViolationError(
                    f"Weather future-event leak in {self.scenario_id}@{self.cutoff_step}: "
                    f"max event_step={max_ev_w}"
                )


class CausalPacketGate:
    """Slices scenario packet tables strictly by ``available_step <= cutoff_step``."""

    def __init__(self, thermal_packets: pd.DataFrame, weather_packets: pd.DataFrame) -> None:
        self._tp = thermal_packets
        self._wp = weather_packets

    def slice_at(self, scenario_id: str, cutoff_step: int) -> CausalPacketSlice:
        tp_s = self._tp[self._tp["scenario_id"] == scenario_id]
        wp_s = self._wp[self._wp["scenario_id"] == scenario_id]

        tp_vis = tp_s[tp_s["available_step"] <= cutoff_step].copy().reset_index(drop=True)
        wp_vis = wp_s[wp_s["available_step"] <= cutoff_step].copy().reset_index(drop=True)

        # Deterministic ordering by (event_step, available_step, packet_id).
        if len(tp_vis):
            tp_vis = tp_vis.sort_values(["event_step", "available_step", "packet_id"]).reset_index(drop=True)
        if len(wp_vis):
            wp_vis = wp_vis.sort_values(["event_step", "available_step", "packet_id"]).reset_index(drop=True)

        n_tp_blocked = int(len(tp_s) - len(tp_vis))
        n_wp_blocked = int(len(wp_s) - len(wp_vis))
        n_tp_valid = int(tp_vis["is_valid"].sum()) if len(tp_vis) else 0

        digest = canonical_sha256(
            {
                "scenario_id": scenario_id,
                "cutoff_step": int(cutoff_step),
                "n_tp": int(len(tp_vis)),
                "n_tp_valid": n_tp_valid,
                "tp_max_avail": int(tp_vis["available_step"].max()) if len(tp_vis) else -1,
                "n_wp": int(len(wp_vis)),
                "wp_max_avail": int(wp_vis["available_step"].max()) if len(wp_vis) else -1,
                "tp_last_id": str(tp_vis["packet_id"].iloc[-1]) if len(tp_vis) else "",
                "wp_last_id": str(wp_vis["packet_id"].iloc[-1]) if len(wp_vis) else "",
            }
        )

        sl = CausalPacketSlice(
            scenario_id=scenario_id,
            cutoff_step=int(cutoff_step),
            thermal=tp_vis,
            weather=wp_vis,
            n_thermal_total_available=int(len(tp_vis)),
            n_thermal_valid_available=n_tp_valid,
            n_thermal_future_blocked=n_tp_blocked,
            n_weather_available=int(len(wp_vis)),
            n_weather_future_blocked=n_wp_blocked,
            audit_digest=digest,
        )
        sl.assert_no_leakage()
        return sl
