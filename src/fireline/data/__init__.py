"""Data engineering package: schemas, synthetic generator, and preprocessing pipeline."""

from fireline.data.preprocessing import compute_terrain_derivatives, load_and_preprocess_scenario
from fireline.data.schemas import CellState, DataQualityReport, ScenarioBundle, WeatherStep
from fireline.data.synthetic_generator import (
    SCENARIO_CATALOG,
    SyntheticScenarioSpec,
    generate_synthetic_scenario_files,
)

__all__ = [
    "SCENARIO_CATALOG",
    "CellState",
    "DataQualityReport",
    "ScenarioBundle",
    "SyntheticScenarioSpec",
    "compute_terrain_derivatives",
    "generate_synthetic_scenario_files",
    "load_and_preprocess_scenario",
    "WeatherStep",
]
