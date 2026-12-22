"""Spec-agnostic boundary dataclasses and Protocol interfaces for THE FIRELINE.

No dataset schemas, ML feature names, physical fire constants, or operational
constraints are defined here. Concrete implementations will bind strictly to
the official specifications once provided.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class SimulationState:
    """Immutable snapshot of grid layers and agent states at a discrete step."""

    step_index: int
    elapsed_minutes: int
    layers: Mapping[str, np.ndarray]
    agent_states: tuple[Any, ...]
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class ModelSpec:
    """Immutable contract describing an externally trained local ML artifact."""

    model_id: str
    framework: str
    artifact_path: Path
    sha256: str
    feature_names: tuple[str, ...]
    output_schema: Mapping[str, Any]


@dataclass(frozen=True)
class GridPath:
    """Result returned by deterministic grid pathfinding."""

    cells: tuple[tuple[int, int], ...]
    total_cost: float
    reachable: bool
    expanded_nodes: int


@dataclass(frozen=True)
class AssignmentResult:
    """Result returned by gated linear sum (Hungarian) assignment."""

    pairs: tuple[tuple[int, int], ...]
    unassigned_rows: tuple[int, ...]
    unassigned_cols: tuple[int, ...]
    total_cost: float
    optimal: bool
    maximize: bool


@dataclass(frozen=True)
class EvaluationResult:
    """Summary record for a single policy/scenario/seed evaluation run."""

    scenario_id: str
    policy_name: str
    seed: int
    metrics: Mapping[str, float]
    constraint_violations: int
    runtime_seconds: float
    manifest_sha256: str


class TransitionKernel(Protocol):
    """Physics-informed CA step interface (equations supplied per official spec)."""

    def step(
        self,
        state: SimulationState,
        external_inputs: Mapping[str, Any],
        ml_outputs: Mapping[str, np.ndarray] | None,
        suppression_delta: Mapping[str, np.ndarray] | None,
        rng: np.random.Generator,
    ) -> SimulationState: ...


class ModelPredictor(Protocol):
    """Inference interface for verified local LightGBM / XGBoost artifacts."""

    spec: ModelSpec

    def predict(self, features: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]: ...


class CostMap(Protocol):
    """Defines traversal feasibility and step cost for grid routing."""

    def is_traversable(self, r: int, c: int, agent_type: str, state: SimulationState | None) -> bool: ...

    def step_cost(
        self,
        src: tuple[int, int],
        dst: tuple[int, int],
        agent_type: str,
        state: SimulationState | None,
    ) -> float: ...


class PlannerPolicy(Protocol):
    """Strategy interface implemented by greedy baseline and constraint-aware optimizers."""

    name: str

    def plan_step(
        self,
        state: SimulationState,
        ml_outputs: Mapping[str, np.ndarray] | None,
        constraints: Mapping[str, Any],
        cost_map: CostMap,
        rng: np.random.Generator,
    ) -> Sequence[Any]: ...
