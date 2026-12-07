"""Verify environmental loads, their switch, and Sun pointing geometry."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Support the pytest console script as well as python -m pytest.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.controller import ADCSController, ControllerConfig, ControlMode
from src.dynamics import EARTH_MU, EARTH_SPIN, Environment, cube_sat, initial_orbit, sun_pointing_attitude
from src.math_utils import euler_to_quaternion, quaternion_to_dcm


@pytest.mark.parametrize(
    ("form_factor", "residual_scale", "offset"),
    [
        ("1U", 1.0 / 3.0, (0.006, -0.004, 0.004)),
        ("3U", 1.0, (0.006, -0.004, 0.012)),
        ("6U", 2.0, (0.006, -0.008, 0.012)),
    ],
)
def test_environment_loads_follow_body_geometry(
    form_factor: str, residual_scale: float, offset: tuple[float, float, float]
) -> None:
    """Match the three body-frame torque equations for each nominal spacecraft."""
    satellite = cube_sat(form_factor)
    environment = Environment(satellite)
    r, v = initial_orbit()
    q = euler_to_quaternion(np.deg2rad((21.0, -33.0, 11.0)))
    inertial_to_body = quaternion_to_dcm(q).T
    sample = environment.sample(r, v, q)

    radius = np.linalg.norm(r)
    nadir = -inertial_to_body @ r / radius
    gravity_gradient = (3.0 * EARTH_MU / radius**3) * np.cross(nadir, satellite.inertia @ nadir)
    residual_dipole = residual_scale * np.array([0.010, -0.006, 0.008])
    magnetic_torque = np.cross(residual_dipole, inertial_to_body @ sample.magnetic_field)

    velocity = inertial_to_body @ (v - np.cross([0.0, 0.0, EARTH_SPIN], r))
    speed = np.linalg.norm(velocity)
    velocity_unit = velocity / speed
    x, y, z = satellite.dimensions
    area = np.dot([y * z, x * z, x * y], np.abs(velocity_unit))
    force = -0.5 * environment.density_500km * speed**2 * environment.drag_coefficient * area * velocity_unit
    aerodynamic_torque = np.cross(offset, force)

    np.testing.assert_allclose(sample.gravity_gradient, gravity_gradient, rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(sample.magnetic_dipole, magnetic_torque, rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(sample.aerodynamic_drag, aerodynamic_torque, rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(sample.total_torque, gravity_gradient + magnetic_torque + aerodynamic_torque)


def test_disabling_disturbances_removes_rk4_loads_and_keeps_references() -> None:
    """Suppress external disturbance torques without dropping guidance references."""
    environment = Environment(cube_sat("3U"))
    r, v = initial_orbit()
    q = euler_to_quaternion([0.2, -0.4, 0.3])
    omega = np.zeros(3)
    on = environment.sample(r, v, q)
    off = environment.sample(r, v, q, include_disturbances=False)
    np.testing.assert_array_equal(on.magnetic_field, off.magnetic_field)
    np.testing.assert_array_equal(on.sun_direction, off.sun_direction)
    assert on.sun_visible == off.sun_visible
    np.testing.assert_array_equal(off.total_torque, np.zeros(3))

    step_s = 0.05
    _, _, q_free, omega_free = environment.step(r, v, q, omega, np.zeros(3), step_s, include_disturbances=False)
    _, _, q_loaded, omega_loaded = environment.step(r, v, q, omega, np.zeros(3), step_s)
    np.testing.assert_allclose(q_free, q, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(omega_free, omega)
    assert np.linalg.norm(q_loaded) == pytest.approx(1.0)
    initial_acceleration = np.linalg.solve(environment.satellite.inertia, on.total_torque)
    np.testing.assert_allclose(omega_loaded, initial_acceleration * step_s, rtol=1e-4, atol=1e-11)


def test_environment_accepts_explicit_disturbance_vectors() -> None:
    """Keep a caller's configured residual moment and pressure offset in SI units."""
    r, v = initial_orbit()
    q = euler_to_quaternion([0.0, 0.0, 0.0])
    residual_dipole = (0.01, 0.002, -0.003)
    environment = Environment(cube_sat("6U"), residual_dipole=residual_dipole, center_of_pressure=(0.0, 0.0, 0.0))
    result = environment.sample(r, v, q)
    np.testing.assert_allclose(result.magnetic_dipole, np.cross(residual_dipole, result.magnetic_field))
    np.testing.assert_array_equal(result.aerodynamic_drag, np.zeros(3))


def test_wheel_unloading_switch_does_not_disable_bdot() -> None:
    """Disable coil assistance for a loaded wheel array independently of detumbling."""
    inertia = cube_sat("3U").inertia
    enabled = ControllerConfig(dump_threshold_fraction=0.0, enable_momentum_unloading=True)
    disabled = ControllerConfig(dump_threshold_fraction=0.0, enable_momentum_unloading=False)
    q = euler_to_quaternion([0.0, 0.0, 0.0])
    slew = euler_to_quaternion([0.0, 0.0, 0.5])
    zero_rate = np.zeros(3)
    field = np.array([25e-6, 0.0, 0.0])

    unloading = ADCSController(inertia, ControlMode.POINTING, enabled)
    wheels_only = ADCSController(inertia, ControlMode.POINTING, disabled)
    for controller in (unloading, wheels_only):
        controller.step(q, zero_rate, slew, field, 0.25)
    on = unloading.step(q, zero_rate, q, field, 0.25)
    off = wheels_only.step(q, zero_rate, q, field, 0.25)
    np.testing.assert_allclose(on.wheel_momentum, off.wheel_momentum)
    assert on.magnetic_torque @ on.wheel_momentum < 0.0
    np.testing.assert_array_equal(off.magnetic_dipole, np.zeros(3))

    spin = np.array([0.0, 0.2, 0.0])
    detumble = ADCSController(inertia, ControlMode.BDOT, disabled)
    output = detumble.step(q, spin, q, field, 0.25)
    assert output.magnetic_torque @ spin < 0.0


@pytest.mark.parametrize("sun_direction", [(0.77, 0.55, 0.32), (1.0, 0.0, 0.0)])
def test_sun_target_is_a_right_handed_body_to_inertial_frame(sun_direction: tuple[float, float, float]) -> None:
    """Align the body +Z boresight precisely, including near the roll-reference axis."""
    sun = np.asarray(sun_direction)
    rotation = quaternion_to_dcm(sun_pointing_attitude(sun))
    np.testing.assert_allclose(rotation[:, 2], sun / np.linalg.norm(sun), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-14)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
