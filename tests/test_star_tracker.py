"""Verify the optional star tracker and its multiplicative filter update."""

from dataclasses import replace

import numpy as np
import pytest

from src.estimator import MEKF
from src.math_utils import euler_to_quaternion, quaternion_angle, quaternion_error
from src.scenarios import FAULT_DEMO_CONFIG, FAULT_SCENARIO, MISSION_SCENARIOS
from src.sensors import SensorConfig, SensorMeasurement, SensorSuite
from src.simulator import POINTING_LIMIT_DEG, run_simulation


def test_tracker_noise_is_seeded_and_leaves_other_sensor_streams_intact() -> None:
    """The enabled tracker yields a repeatable noisy unit quaternion."""
    base = SensorConfig()
    tracked = replace(base, star_tracker_enabled=True)
    baseline = SensorSuite(base, np.random.default_rng(24))
    tracker = SensorSuite(tracked, np.random.default_rng(24))
    replay = SensorSuite(tracked, np.random.default_rng(24))
    attitude = euler_to_quaternion([0.1, -0.3, 0.7])
    rate = np.array([0.2, 0.1, -0.3])
    magnetic = np.array([25e-6, 0.0, -10e-6])
    sun = np.array([0.0, 0.0, 1.0])
    for _ in range(4):
        normal = baseline.sample(attitude, rate, magnetic, sun, 0.25)
        reading = tracker.sample(attitude, rate, magnetic, sun, 0.25)
        repeated = replay.sample(attitude, rate, magnetic, sun, 0.25)
        assert normal.star_tracker is None
        assert reading.star_tracker is not None
        np.testing.assert_array_equal(reading.star_tracker, repeated.star_tracker)
        np.testing.assert_array_equal(reading.gyro, normal.gyro)
        np.testing.assert_array_equal(reading.magnetic, normal.magnetic)
        np.testing.assert_array_equal(reading.sun, normal.sun)
        assert np.linalg.norm(reading.star_tracker) == pytest.approx(1.0, abs=1e-12)
        assert 0.0 < quaternion_angle(quaternion_error(reading.star_tracker, attitude)) < np.deg2rad(0.5)


def test_mekf_star_tracker_update_handles_quaternion_sign_without_other_references() -> None:
    """The right-local innovation corrects all axes when vector data is unavailable."""
    config = SensorConfig(enabled=False, star_tracker_enabled=True)
    attitude = euler_to_quaternion([0.1, -0.3, 0.7])
    prior = euler_to_quaternion([-0.4, 0.2, 0.3])
    suite = SensorSuite(config, np.random.default_rng(24))
    zero = np.zeros(3)
    positive = suite.sample(attitude, zero, zero, None, 0.0)
    assert positive.star_tracker is not None
    np.testing.assert_allclose(positive.star_tracker, attitude, atol=1e-14)
    negative = SensorMeasurement(zero, zero, None, -positive.star_tracker)
    estimate = MEKF(prior, config).update(positive, zero, None)
    repeated = MEKF(prior, config).update(negative, zero, None)
    np.testing.assert_allclose(estimate, repeated, atol=1e-12)
    assert quaternion_angle(quaternion_error(estimate, attitude)) < np.deg2rad(0.01)


def test_fault_preset_with_star_tracker_recovers_under_disturbances() -> None:
    """The demo retains a mid-slew wheel loss and passes its pointing threshold."""
    preset = MISSION_SCENARIOS[FAULT_SCENARIO]
    assert not preset.sensors.star_tracker_enabled
    assert FAULT_DEMO_CONFIG.sensors.star_tracker_enabled
    result = run_simulation(FAULT_DEMO_CONFIG)
    assert FAULT_DEMO_CONFIG.include_disturbances and np.any(result.disturbance_torques_nm)
    assert result.failure_time_s == 15.0
    assert result.metrics.fault_recovered
    assert result.metrics.steady_state_error_deg < POINTING_LIMIT_DEG
