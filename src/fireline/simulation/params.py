"""Configurable physical parameters for the Rothermel/Alexandridis-inspired CA model.

Documented assumption:
These default parameters define a discrete competition/decision-support CA
approximation calibrated for 100 m cells and 10-minute intervals. They are NOT
certified operational wildfire forecast parameters and should be recalibrated
once the official OOTY HACKS 2026 datasets and specifications are provided.
"""

from __future__ import annotations

from pydantic import Field

from fireline.io.config_loader import StrictConfig


class CAParameters(StrictConfig):
    """Explicit, validated parameters governing CA ignition and extinction."""

    p_base: float = Field(default=0.32, ge=0.0, le=1.0)
    fuel_exponent: float = Field(default=0.80, ge=0.0, le=4.0)
    moisture_coeff: float = Field(default=2.4, ge=0.0, le=15.0)
    wind_c1: float = Field(default=0.055, ge=0.0, le=0.5)
    wind_c2: float = Field(default=0.135, ge=0.0, le=1.0)
    slope_coeff: float = Field(default=3.4, ge=0.0, le=15.0)
    temp_ref_c: float = Field(default=25.0)
    temp_coeff: float = Field(default=0.022, ge=0.0, le=0.2)
    humidity_ref_pct: float = Field(default=40.0, ge=1.0, le=100.0)
    humidity_coeff: float = Field(default=0.014, ge=0.0, le=0.2)
    rain_damping_coeff: float = Field(default=0.70, ge=0.0, le=10.0)
    rain_moisture_gain: float = Field(default=0.022, ge=0.0, le=0.5)
    diagonal_distance_factor: float = Field(default=0.70710678, gt=0.0, le=1.0)
    burn_duration_steps: int = Field(default=5, ge=1, le=24)
    p_max: float = Field(default=0.95, gt=0.0, le=1.0)
    retardant_decay_per_step: float = Field(default=0.04, ge=0.0, le=1.0)
    retardant_suppression_coeff: float = Field(default=4.0, ge=0.0, le=15.0)
    spotting_wind_threshold_mps: float = Field(default=8.5, ge=0.0, le=40.0)
    spotting_base_prob: float = Field(default=0.008, ge=0.0, le=0.2)
