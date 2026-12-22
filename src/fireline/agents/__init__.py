"""Multi-agent firefighting units, dynamic routing, and constraint-enforcing coordinator."""

from fireline.agents.coordinator import (
    MultiAgentCoordinator,
    StepExecutionResult,
    build_unit_cost_map,
    compute_safe_path,
    nearest_depot,
)
from fireline.agents.types import (
    UnitCommand,
    UnitKind,
    UnitSpec,
    UnitState,
    UnitStatus,
    build_default_fleet,
    make_initial_unit_states,
)

__all__ = [
    "MultiAgentCoordinator",
    "StepExecutionResult",
    "UnitCommand",
    "UnitKind",
    "UnitSpec",
    "UnitState",
    "UnitStatus",
    "build_default_fleet",
    "build_unit_cost_map",
    "compute_safe_path",
    "make_initial_unit_states",
    "nearest_depot",
]
