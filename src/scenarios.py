"""Reproducible initial conditions for the dashboard's mission scenarios."""

from dataclasses import replace
from types import MappingProxyType

from src.controller import ControlMode
from src.simulator import SimulationConfig

CUSTOM_SCENARIO = "Custom Manual Setup"
ISS_SCENARIO = "ISS Deployment Detumble (15°/s Tumbling)"
FAULT_SCENARIO = "Mid-Slew Reaction Wheel #1 Failure (Fault Recovery)"
NADIR_SCENARIO = "High-Precision Nadir Earth Observation (Disturbances ON)"
SUN_SCENARIO = "Sun-Safe Power Acquisition Mode"

_MANUAL_DEFAULT = SimulationConfig(target_angles_deg=(0.0, 60.0, 0.0))
MISSION_SCENARIOS = MappingProxyType({
    CUSTOM_SCENARIO: _MANUAL_DEFAULT,
    ISS_SCENARIO: replace(
        _MANUAL_DEFAULT,
        mode=ControlMode.BDOT,
        initial_rates_deg_s=(15.0, 0.0, 0.0),
        target_angles_deg=(0.0, 0.0, 0.0),
        duration_s=3600.0,
        dt_s=0.5,
        controller=replace(_MANUAL_DEFAULT.controller, enable_momentum_unloading=False),
    ),
    FAULT_SCENARIO: replace(
        _MANUAL_DEFAULT, mode=ControlMode.FAULT_RECOVERY, duration_s=30.0, inject_wheel_failure=True,
    ),
    NADIR_SCENARIO: replace(
        _MANUAL_DEFAULT,
        form_factor="6U",
        initial_rates_deg_s=(0.5, 0.0, 0.0),
        target_angles_deg=(0.0, 0.0, 0.0),
        duration_s=120.0,
    ),
    SUN_SCENARIO: replace(
        _MANUAL_DEFAULT,
        initial_rates_deg_s=(2.0, -1.0, 1.0),
        target_angles_deg=(0.0, 0.0, 0.0),
        reference_frame="sun",
    ),
})

_FAULT_PRESET = MISSION_SCENARIOS[FAULT_SCENARIO]
FAULT_DEMO_CONFIG = replace(
    _FAULT_PRESET,
    include_disturbances=True,
    sensors=replace(_FAULT_PRESET.sensors, star_tracker_enabled=True),
)
