"""Verify scenario guidance, mission exports, and benchmark replay data."""

import csv
import sys
from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.controller import ControlMode
from src.dynamics import Environment, cube_sat, initial_orbit
from src.exports import mission_telemetry_csv, monte_carlo_summary_csv
from src.math_utils import quaternion_to_dcm
from src.scenarios import CUSTOM_SCENARIO, FAULT_SCENARIO, ISS_SCENARIO, MISSION_SCENARIOS, NADIR_SCENARIO, SUN_SCENARIO
from src.simulator import run_monte_carlo, run_simulation


def _csv_rows(payload: bytes) -> list[dict[str, str]]:
    """Read a UTF-8 download using the standard CSV parser."""
    return list(csv.DictReader(StringIO(payload.decode("utf-8"))))


def test_review_presets_define_distinct_missions() -> None:
    """The ISS, fault, nadir, and Sun presets express their advertised goals."""
    assert len(MISSION_SCENARIOS) == 5
    assert next(iter(MISSION_SCENARIOS)) == CUSTOM_SCENARIO
    iss = MISSION_SCENARIOS[ISS_SCENARIO]
    assert iss.mode is ControlMode.BDOT
    assert np.linalg.norm(iss.initial_rates_deg_s) == 15.0
    fault = MISSION_SCENARIOS[FAULT_SCENARIO]
    assert fault.mode is ControlMode.FAULT_RECOVERY and fault.inject_wheel_failure
    nadir = MISSION_SCENARIOS[NADIR_SCENARIO]
    assert nadir.reference_frame == "nadir" and nadir.include_disturbances
    assert nadir.target_angles_deg == (0.0, 0.0, 0.0)
    assert MISSION_SCENARIOS[SUN_SCENARIO].reference_frame == "sun"


def test_sun_safe_acquires_sun_and_accepts_disturbances_off() -> None:
    """The closed loop acquires the modeled Sun from a misaligned attitude."""
    config = replace(MISSION_SCENARIOS[SUN_SCENARIO], include_disturbances=False)
    result = run_simulation(config)
    r, _ = initial_orbit()
    _, sun, visible = Environment(cube_sat(config.form_factor)).references(r)
    assert visible
    assert result.pointing_error_deg[0] > 20.0
    for target in (result.target_attitudes[0], result.target_attitudes[-1]):
        np.testing.assert_allclose(quaternion_to_dcm(target)[:, 2], sun, atol=1e-12)
    assert result.metrics.steady_state_error_deg < 0.5
    assert not np.any(result.disturbance_torques_nm)


def test_mission_csv_keeps_full_clock_and_signed_actuator_channels() -> None:
    """Download all samples and distinguish motor torque from rotor speed after the fault."""
    result = run_simulation(MISSION_SCENARIOS[FAULT_SCENARIO])
    rows = _csv_rows(mission_telemetry_csv(result))
    assert len(rows) == len(result.times_s)
    assert [float(row["time_s"]) for row in rows] == pytest.approx(result.times_s)
    assert float(rows[0]["omega_y_deg_s"]) == pytest.approx(-0.5)
    assert float(rows[-1]["pointing_error_deg"]) == result.metrics.final_pointing_error_deg
    assert float(rows[-1]["mekf_estimation_error_deg"]) == result.estimation_error_deg[-1]
    fault_index = int(np.flatnonzero(result.failed_wheels[:, 0])[0])
    assert float(rows[fault_index]["time_s"]) == 15.0
    assert rows[fault_index - 1]["rw1_failed"] == "0"
    assert rows[fault_index]["rw1_failed"] == "1"
    assert float(rows[fault_index]["rw1_motor_torque_nm"]) == 0.0
    assert result.pointing_error_deg[fault_index] > 0.5
    assert result.metrics.fault_recovered is True
    assert float(rows[-1]["rw1_speed_rpm"]) == result.wheel_rpm[fault_index, 0]
    for wheel in range(2, 5):
        assert float(rows[fault_index][f"rw{wheel}_motor_torque_nm"]) == result.wheel_motor_torques_nm[fault_index, wheel - 1]


def test_monte_carlo_csv_replays_each_trial() -> None:
    """An exported seed and initial rate recreate the archived final error."""
    config = MISSION_SCENARIOS[FAULT_SCENARIO]
    report = run_monte_carlo(config, n_trials=2, seed=2026)
    rows = _csv_rows(monte_carlo_summary_csv(report))
    assert len(rows) == 2
    for index, (row, trial) in enumerate(zip(rows, report.trials, strict=True), start=1):
        assert int(row["trial"]) == index
        assert int(row["seed"]) == trial.seed
        rates = (
            float(row["initial_omega_x_deg_s"]),
            float(row["initial_omega_y_deg_s"]),
            float(row["initial_omega_z_deg_s"]),
        )
        replay = run_simulation(replace(config, seed=int(row["seed"]), initial_rates_deg_s=rates))
        assert float(row["final_pointing_error_deg"]) == replay.metrics.final_pointing_error_deg
        assert float(row["steady_state_rms_error_deg"]) == replay.metrics.steady_state_error_deg
        assert row["fault_recovery_status"] == "recovered"
        assert float(row["settling_time_s"]) == replay.metrics.settling_time_s


def test_monte_carlo_csv_preserves_missing_settling_time() -> None:
    """A short mission exports an empty settling cell and explicit fault status."""
    config = replace(MISSION_SCENARIOS[CUSTOM_SCENARIO], duration_s=0.75)
    row, = _csv_rows(monte_carlo_summary_csv(run_monte_carlo(config, n_trials=1)))
    assert row["settling_time_s"] == ""
    assert row["fault_recovery_status"] == "not_injected"
