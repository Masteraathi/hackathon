"""Optimization contracts, gated Hungarian assignment, baseline & constrained planners."""

from fireline.optimization.base import AssignmentResult, PlannerPolicy
from fireline.optimization.constrained import ConstrainedHungarianPlanner
from fireline.optimization.greedy_baseline import GreedyNearestPlanner, NoInterventionPlanner
from fireline.optimization.hungarian import solve_hungarian_assignment
from fireline.optimization.rolling_horizon import RollingHorizonMPCPlanner

__all__ = [
    "AssignmentResult",
    "ConstrainedHungarianPlanner",
    "GreedyNearestPlanner",
    "NoInterventionPlanner",
    "PlannerPolicy",
    "RollingHorizonMPCPlanner",
    "solve_hungarian_assignment",
]
