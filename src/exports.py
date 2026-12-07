"""CSV serialization for the active mission and seeded benchmark."""

import csv
from io import StringIO

import numpy as np

from src.simulator import MonteCarloResult, SimulationResult


def mission_telemetry_csv(result: SimulationResult) -> bytes:
    """Return the full sample grid as UTF-8 CSV with units in each header."""
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    wheels = range(1, 5)
    writer.writerow((
        "time_s", "pointing_error_deg", "mekf_estimation_error_deg",
        "omega_x_deg_s", "omega_y_deg_s", "omega_z_deg_s",
        *(f"rw{wheel}_speed_rpm" for wheel in wheels),
        *(f"rw{wheel}_motor_torque_nm" for wheel in wheels),
        *(f"rw{wheel}_failed" for wheel in wheels),
    ))
    for time, pointing, estimation, rates, speeds, torques, failed in zip(
        result.times_s,
        result.pointing_error_deg,
        result.estimation_error_deg,
        np.rad2deg(result.body_rates_rad_s),
        result.wheel_rpm,
        result.wheel_motor_torques_nm,
        result.failed_wheels,
        strict=True,
    ):
        writer.writerow((time, pointing, estimation, *rates, *speeds, *torques, *map(int, failed)))
    return buffer.getvalue().encode("utf-8")


def monte_carlo_summary_csv(report: MonteCarloResult) -> bytes:
    """Return one row per trial with its replay seed, initial rates, and outcomes."""
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow((
        "trial", "seed", "initial_omega_x_deg_s", "initial_omega_y_deg_s", "initial_omega_z_deg_s",
        "settling_time_s", "final_pointing_error_deg", "steady_state_rms_error_deg",
        "fault_recovery_status", "peak_wheel_rpm", "control_energy_j",
    ))
    for index, trial in enumerate(report.trials, start=1):
        if trial.fault_recovered is None:
            status = "not_injected"
        else:
            status = "recovered" if trial.fault_recovered else "unsettled"
        writer.writerow((
            index, trial.seed, *trial.initial_rates_deg_s, trial.settling_time_s,
            trial.final_pointing_error_deg, trial.steady_state_error_deg, status,
            trial.peak_wheel_rpm, trial.control_energy_j,
        ))
    return buffer.getvalue().encode("utf-8")
