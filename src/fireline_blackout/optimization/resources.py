"""Exact firefighting unit specification loader & hard-constraint verifier for resources.csv."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from fireline_blackout.core.grid import GridSpec


@dataclass(frozen=True)
class ResourceSpec:
    """Immutable specification loaded verbatim from core_reference/resources.csv."""

    unit_id: str
    start_cell: str
    start_rc: tuple[int, int]
    speed_m_per_min: float
    capacity_cells: int
    cooldown_min: float

    @property
    def step_budget_m(self) -> float:
        return self.speed_m_per_min * 10.0

    @property
    def cooldown_steps(self) -> int:
        return int(math.ceil(self.cooldown_min / 10.0))


@dataclass
class ResourceState:
    """Mutable per-unit operational state during closed-loop containment execution."""

    spec: ResourceSpec
    pos: tuple[int, int]
    capacity_left: int
    cooldown_min_left: float
    status: str = "IDLE"  # IDLE | EN_ROUTE | SUPPRESSING | COOLDOWN | REFILLING
    assigned_target: tuple[int, int] | None = None
    last_path: tuple[tuple[int, int], ...] = ()
    total_distance_m: float = 0.0
    total_cells_suppressed: int = 0
    total_refills: int = 0

    def clone(self) -> "ResourceState":
        return ResourceState(
            spec=self.spec,
            pos=self.pos,
            capacity_left=self.capacity_left,
            cooldown_min_left=self.cooldown_min_left,
            status=self.status,
            assigned_target=self.assigned_target,
            last_path=self.last_path,
            total_distance_m=self.total_distance_m,
            total_cells_suppressed=self.total_cells_suppressed,
            total_refills=self.total_refills,
        )


def load_resources(resources_df: pd.DataFrame, grid: GridSpec | None = None) -> tuple[ResourceSpec, ...]:
    """Load exact U1..U6 specifications without modifying any constraint values."""
    g = grid or GridSpec()
    specs: list[ResourceSpec] = []
    for _, row in resources_df.iterrows():
        cid = str(row["start_cell"]).strip()
        rc = g.cell_id_to_rc(cid)
        specs.append(
            ResourceSpec(
                unit_id=str(row["unit_id"]).strip(),
                start_cell=cid,
                start_rc=rc,
                speed_m_per_min=float(row["speed_m_per_min"]),
                capacity_cells=int(row["capacity_cells"]),
                cooldown_min=float(row["cooldown_min"]),
            )
        )
    return tuple(specs)


def init_fleet(specs: tuple[ResourceSpec, ...]) -> list[ResourceState]:
    return [
        ResourceState(
            spec=s,
            pos=s.start_rc,
            capacity_left=s.capacity_cells,
            cooldown_min_left=0.0,
            status="IDLE",
            last_path=(s.start_rc,),
        )
        for s in specs
    ]
