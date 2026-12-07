"""Verification cases for flight dynamics, estimation, and closed-loop control."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Make the repository importable for both pytest.exe and python -m pytest.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.controller import ADCSController, ControllerConfig, ControlMode, WHEEL_AXES
from src.dynamics import EARTH_MU, Environment, cube_sat, initial_orbit, rk4_step
from src.math_utils import (
    euler_to_quaternion,
    quaternion_angle,
    quaternion_error,
    quaternion_to_dcm,
    quaternion_to_euler,
)
from src.sensors import SensorConfig, SensorSuite
from src.simulator import SimulationConfig, run_monte_carlo, run_simulation


def test_quaternion_conventions() -> None:
    """Yaw rotates body X into inertial Y and q and -q have the same attitude."""
    angles = np.deg2rad([0.0, 0.0, 90.0])
    q = euler_to_quaternion(angles)
    np.testing.assert_allclose(quaternion_to_dcm(q) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(quaternion_to_euler(q), angles, atol=1e-12)
    assert quaternion_angle(quaternion_error(-q, q)) < 1e-12


def test_rk4_preserves_unit_quaternion_over_1000_steps() -> None:
    """Check the accepted quaternion at every step of a forced trajectory."""
    inertia = cube_sat("3U").inertia
    q = euler_to_quaternion([0.2, -0.3, 0.8])
    omega = np.array([0.7, -0.5, 1.3])
    torque = np.array([1e-5, -2e-5, 3e-5])
    for _ in range(1000):
        q, omega = rk4_step(q, omega, inertia, torque, 0.02)
        assert abs(np.linalg.norm(q) - 1.0) < 1e-10


def test_asymmetric_torque_free_rotation_conserves_energy_and_momentum() -> None:
    """Check angular momentum magnitude, direction, and energy without torque."""
    inertia = cube_sat("3U").inertia
    q = euler_to_quaternion([0.1, 0.3, -0.4])
    omega = np.array([0.9, 1.1, 1.5])
    initial_h = quaternion_to_dcm(q) @ (inertia @ omega)
    initial_energy = 0.5 * omega @ inertia @ omega
    initial_norm = np.linalg.norm(initial_h)
    for _ in range(1000):
        q, omega = rk4_step(q, omega, inertia, np.zeros(3), 0.01)
        momentum = inertia @ omega
        assert abs(np.linalg.norm(momentum) - initial_norm) < 1e-7
        assert abs(0.5 * omega @ momentum - initial_energy) < 1e-7
        np.testing.assert_allclose(quaternion_to_dcm(q) @ momentum, initial_h, rtol=0, atol=1e-7)


def test_unforced_orbit_and_nadir_frame() -> None:
    """Verify translational conservation and a valid nadir frame over an orbit arc."""
    environment = Environment(cube_sat("6U"))
    r, v = initial_orbit()
    r_initial = r.copy()
    initial_h = np.cross(r, v)
    initial_energy = float(0.5 * (v @ v) - EARTH_MU / np.linalg.norm(r))
    q = np.array([1.0, 0.0, 0.0, 0.0])
    omega = np.zeros(3)
    for _ in range(500):
        r, v, q, omega = environment.step(r, v, q, omega, np.zeros(3), 2.0, include_disturbances=False)
    assert np.linalg.norm(r - r_initial) > 1_000_000.0
    assert 0.5 * (v @ v) - EARTH_MU / np.linalg.norm(r) == pytest.approx(initial_energy, rel=1e-10)
    np.testing.assert_allclose(np.cross(r, v), initial_h, rtol=1e-10, atol=1e-5)
    nadir = environment.sample(r, v, q).nadir_attitude
    np.testing.assert_allclose(quaternion_to_dcm(nadir)[:, 2], -r / np.linalg.norm(r), atol=1e-12)


def test_bdot_actuator_removes_energy_with_dipole_saturation() -> None:
    """The standard dipole torque sign must keep rotational power negative."""
    config = ControllerConfig(max_dipole=0.025)
    controller = ADCSController(cube_sat("1U").inertia, ControlMode.BDOT, config)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    omega = np.array([0.2, 0.0, 0.0])
    field = np.array([0.0, 0.0, 30e-6])
    output = controller.step(q, omega, q, field, 0.25)
    assert omega @ output.torque < 0.0
    assert np.max(np.abs(output.magnetic_dipole)) == pytest.approx(config.max_dipole)
    assert not np.any(output.wheel_rpm)


def test_bdot_detumbles_from_15_degrees_per_second() -> None:
    """Detumble a multi-axis 3U spin using only saturated magnetic torquers."""
    result = run_simulation(SimulationConfig(
        form_factor="3U", mode=ControlMode.BDOT, initial_rates_deg_s=(9.0, 12.0, 0.0),
        duration_s=3600.0, dt_s=0.5,
    ))
    speed = np.rad2deg(np.linalg.norm(result.body_rates_rad_s, axis=1))
    assert speed[0] == pytest.approx(15.0)
    assert np.max(speed[-21:]) < 0.5
    assert result.metrics.settling_time_s is not None
    assert result.metrics.control_energy_j > 0.0


def test_pointing_converges_from_60_degree_slew() -> None:
    """Track a rotating nadir-relative reference with disturbances enabled."""
    result = run_simulation(SimulationConfig(target_angles_deg=(0.0, 60.0, 0.0)))
    assert result.pointing_error_deg[0] == pytest.approx(60.0)
    assert result.metrics.steady_state_error_deg < 0.2
    assert result.metrics.settling_time_s is not None
    assert np.any(result.disturbance_torques_nm)


def test_mekf_estimates_attitude_and_bias_under_mems_noise() -> None:
    """Recover true attitude from a misaligned initial estimate and noisy sensors."""
    result = run_simulation(SimulationConfig(sensor_noise=True, seed=42))
    assert result.estimation_error_deg[0] > 0.5
    tail = result.times_s >= result.times_s[-1] - 10.0
    assert np.max(result.estimation_error_deg[tail]) < 0.5
    assert np.linalg.norm(result.gyro_bias_rad_s[0]) > np.deg2rad(0.1)
    assert np.linalg.norm(result.gyro_bias_rad_s[-1] - result.gyro_bias_rad_s[0]) > 0.0
    bias_error = np.linalg.norm(result.estimated_gyro_bias_rad_s[-1] - result.gyro_bias_rad_s[-1])
    assert np.rad2deg(bias_error) < 0.1


def test_single_wheel_failure_recovers_during_slew() -> None:
    """Disable an active wheel at an off-grid midpoint and recover with three."""
    config = SimulationConfig(
        form_factor="6U", mode=ControlMode.FAULT_RECOVERY, duration_s=30.3,
        target_angles_deg=(60.0, 0.0, 0.0), sensor_noise=False,
    )
    result = run_simulation(config)
    fault = np.flatnonzero(result.failed_wheels[:, 0])[0]
    assert result.failure_time_s == config.duration_s / 2.0 == result.times_s[fault]
    assert result.pointing_error_deg[fault] > 0.5
    assert np.any(np.abs(result.wheel_motor_torques_nm[:fault, 0]) > 1e-5)
    assert not np.any(result.failed_wheels[:, 1:])
    assert not np.any(result.wheel_motor_torques_nm[fault:, 0])
    np.testing.assert_array_equal(result.wheel_rpm[fault:, 0], result.wheel_rpm[fault, 0])
    assert np.all(np.max(np.abs(result.wheel_motor_torques_nm[fault:, 1:]), axis=0) > 1e-7)
    assert result.metrics.fault_recovered is True
    assert result.metrics.steady_state_error_deg < 0.5


def test_wheel_motor_limits_and_all_single_failure_geometries() -> None:
    """Check saturation and retain three torque axes after losing any one rotor."""
    config = ControllerConfig(max_wheel_torque=1e-3, max_wheel_rpm=25.0)
    controller = ADCSController(cube_sat("6U").inertia, ControlMode.POINTING, config)
    q = euler_to_quaternion([0.0, 0.0, 0.0])
    target = euler_to_quaternion([1.0, 0.4, -0.6])
    observed = []
    for _ in range(12):
        output = controller.step(q, np.zeros(3), target, np.array([0.0, 0.0, 30e-6]), 0.025)
        observed.append(float(np.max(np.abs(output.wheel_torque))))
        assert np.max(np.abs(output.wheel_rpm)) <= config.max_wheel_rpm + 1e-10
    assert max(observed) == pytest.approx(config.max_wheel_torque, abs=1e-12)
    assert np.max(np.abs(controller.wheel_rpm)) == pytest.approx(config.max_wheel_rpm)
    assert np.linalg.matrix_rank(WHEEL_AXES) == 3
    for wheel in range(4):
        assert np.linalg.matrix_rank(np.delete(WHEEL_AXES, wheel, axis=1)) == 3


def test_sun_sensor_drops_out_in_eclipse() -> None:
    """A shadowed craft still reports gyro and field readings."""
    environment = Environment(cube_sat("1U"))
    r, _ = initial_orbit()
    _, sun, _ = environment.references(r)
    field, _, sun_visible = environment.references(-np.linalg.norm(r) * sun)
    assert not sun_visible
    suite = SensorSuite(SensorConfig(enabled=False), np.random.default_rng(0))
    q = np.array([1.0, 0.0, 0.0, 0.0])
    measurement = suite.sample(q, np.zeros(3), field, sun if sun_visible else None, 0.0)
    assert measurement.sun is None
    np.testing.assert_array_equal(measurement.magnetic, field)


def test_monte_carlo_is_seeded_and_reports_progress() -> None:
    """Each randomized trial has repeatable metrics and a counted progress update."""
    config = SimulationConfig(duration_s=10.0, dt_s=0.5)
    calls: list[tuple[int, int]] = []

    def note_progress(completed: int, total: int) -> None:
        calls.append((completed, total))

    result = run_monte_carlo(config, n_trials=3, seed=23, progress=note_progress)
    assert calls == [(1, 3), (2, 3), (3, 3)]
    assert result == run_monte_carlo(config, n_trials=3, seed=23)
    assert len({trial.peak_wheel_rpm for trial in result.trials}) == 3
    assert result.pass_rate == sum(trial.steady_state_error_deg < 0.5 for trial in result.trials) / 3
