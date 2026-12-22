"""Multi-agent firefighting unit specifications, states, and action contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

UnitKind = Literal["ENGINE", "HOTSHOT", "AIRTANKER"]


class UnitStatus(str, Enum):
    IDLE = "IDLE"
    EN_ROUTE = "EN_ROUTE"
    SUPPRESSING = "SUPPRESSING"
    REFILLING = "REFILLING"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True)
class UnitSpec:
    """Immutable operational parameters for one firefighting unit type."""

    unit_id: str
    kind: UnitKind
    home_depot: tuple[int, int]
    speed_cells_per_step: int       # Max A* movement steps per 10-min interval
    max_capacity: int               # Max suppression actions before depot refill
    refill_cooldown_steps: int      # Mandatory cooldown intervals at depot
    action_cooldown_steps: int      # Optional rest steps after suppression
    suppress_radius: int            # Chebyshev radius (0=single cell, 1=3x3 patch)
    retardant_strength: float       # Added retardant [0, 1] on unburned/buffered cells
    is_aerial: bool
    can_cut_fireline: bool


@dataclass(frozen=True)
class UnitState:
    """Mutable-via-replacement snapshot of an agent at a discrete 10-min step."""

    spec: UnitSpec
    position: tuple[int, int]
    capacity_left: int
    cooldown_left: int
    status: UnitStatus
    assigned_target: tuple[int, int] | None
    last_path: tuple[tuple[int, int], ...]
    total_distance_cells: int
    total_payload_used: int
    total_actions: int


@dataclass(frozen=True)
class UnitCommand:
    """Planned command for a single unit during one 10-minute interval."""

    unit_id: str
    target_cell: tuple[int, int] | None
    action: Literal["SUPPRESS", "REFILL", "WAIT"]
    path: tuple[tuple[int, int], ...]


def build_default_fleet(depots: tuple[tuple[int, int], ...]) -> tuple[UnitSpec, ...]:
    """Build the default limited 6-unit multi-agency fleet distributed across depots."""
    if not depots:
        raise ValueError("At least one depot coordinate is required to instantiate a fleet.")
    d0 = depots[0]
    d1 = depots[1] if len(depots) > 1 else depots[0]
    return (
        UnitSpec(
            unit_id="ENG-1",
            kind="ENGINE",
            home_depot=d0,
            speed_cells_per_step=7,
            max_capacity=6,
            refill_cooldown_steps=1,
            action_cooldown_steps=0,
            suppress_radius=0,
            retardant_strength=0.65,
            is_aerial=False,
            can_cut_fireline=False,
        ),
        UnitSpec(
            unit_id="ENG-2",
            kind="ENGINE",
            home_depot=d1,
            speed_cells_per_step=7,
            max_capacity=6,
            refill_cooldown_steps=1,
            action_cooldown_steps=0,
            suppress_radius=0,
            retardant_strength=0.65,
            is_aerial=False,
            can_cut_fireline=False,
        ),
        UnitSpec(
            unit_id="HOT-1",
            kind="HOTSHOT",
            home_depot=d0,
            speed_cells_per_step=5,
            max_capacity=8,
            refill_cooldown_steps=1,
            action_cooldown_steps=0,
            suppress_radius=0,
            retardant_strength=0.55,
            is_aerial=False,
            can_cut_fireline=True,
        ),
        UnitSpec(
            unit_id="HOT-2",
            kind="HOTSHOT",
            home_depot=d1,
            speed_cells_per_step=5,
            max_capacity=8,
            refill_cooldown_steps=1,
            action_cooldown_steps=0,
            suppress_radius=0,
            retardant_strength=0.55,
            is_aerial=False,
            can_cut_fireline=True,
        ),
        UnitSpec(
            unit_id="AIR-1",
            kind="AIRTANKER",
            home_depot=d0,
            speed_cells_per_step=18,
            max_capacity=3,
            refill_cooldown_steps=2,
            action_cooldown_steps=0,
            suppress_radius=1,
            retardant_strength=0.75,
            is_aerial=True,
            can_cut_fireline=False,
        ),
        UnitSpec(
            unit_id="AIR-2",
            kind="AIRTANKER",
            home_depot=d1,
            speed_cells_per_step=18,
            max_capacity=3,
            refill_cooldown_steps=2,
            action_cooldown_steps=0,
            suppress_radius=1,
            retardant_strength=0.75,
            is_aerial=True,
            can_cut_fireline=False,
        ),
    )


def make_initial_unit_states(fleet: tuple[UnitSpec, ...]) -> tuple[UnitState, ...]:
    return tuple(
        UnitState(
            spec=spec,
            position=spec.home_depot,
            capacity_left=spec.max_capacity,
            cooldown_left=0,
            status=UnitStatus.IDLE,
            assigned_target=None,
            last_path=(spec.home_depot,),
            total_distance_cells=0,
            total_payload_used=0,
            total_actions=0,
        )
        for spec in fleet
    )
