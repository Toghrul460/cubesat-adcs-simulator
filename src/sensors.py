"""Seeded gyro, magnetometer, Sun sensor, and optional star tracker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

from .math_utils import (
    normalize_quaternion,
    quaternion_multiply,
    quaternion_to_dcm,
    rotation_vector_to_quaternion,
)

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class SensorConfig:
    """Per-axis noise levels in SI units; direction noise is dimensionless."""

    enabled: bool = True
    gyro_noise_std: float = float(np.deg2rad(0.025))
    gyro_bias_walk: float = float(np.deg2rad(0.003))
    magnetic_direction_std: float = 0.008
    sun_direction_std: float = 0.004
    initial_gyro_bias_std: float = float(np.deg2rad(0.2))
    star_tracker_enabled: bool = False
    star_tracker_noise_rad: float = float(np.deg2rad(0.05))

    def __post_init__(self) -> None:
        """Check the sensor noise specification."""
        noise = (
            self.gyro_noise_std, self.gyro_bias_walk, self.magnetic_direction_std,
            self.sun_direction_std, self.initial_gyro_bias_std, self.star_tracker_noise_rad,
        )
        if any(not np.isfinite(value) or value < 0.0 for value in noise):
            raise ValueError("Sensor noise levels must be finite and nonnegative.")


@dataclass(frozen=True)
class SensorMeasurement:
    """Body-frame sensor readings and an optional body-to-inertial quaternion."""

    gyro: Vector
    magnetic: Vector
    sun: Vector | None
    star_tracker: Vector | None = None


class SensorSuite:
    """Generate independent Gaussian noise with a Brownian gyro bias state."""

    def __init__(self, config: SensorConfig, rng: Generator) -> None:
        self.config = config
        self._rng = rng
        # Enabling the tracker leaves the other seeded sensor noise streams intact.
        self._star_tracker_rng = rng.spawn(1)[0] if config.star_tracker_enabled else None
        self._gyro_bias = np.zeros(3)
        if config.enabled:
            self._gyro_bias = rng.normal(0.0, config.initial_gyro_bias_std, 3)

    @property
    def gyro_bias(self) -> Vector:
        """Return the true current bias for simulation diagnostics."""
        return self._gyro_bias.copy()

    def sample(
        self,
        q_true: Vector,
        omega_true: Vector,
        magnetic_i: Vector,
        sun_i: Vector | None,
        dt: float,
    ) -> SensorMeasurement:
        """Sample the current truth and advance the bias by elapsed time in seconds."""
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError("Sensor sample interval must be finite and nonnegative.")
        inertial_to_body = quaternion_to_dcm(q_true).T
        gyro = np.array(omega_true, dtype=float, copy=True)
        magnetic = inertial_to_body @ magnetic_i
        sun = None
        if sun_i is not None:
            sun_norm = np.linalg.norm(sun_i)
            if sun_norm == 0.0 or not np.isfinite(sun_norm):
                raise ValueError("Sun direction must be finite and nonzero.")
            sun = inertial_to_body @ (sun_i / sun_norm)
        config = self.config
        if config.enabled:
            if dt > 0.0:
                self._gyro_bias += self._rng.normal(0.0, config.gyro_bias_walk * np.sqrt(dt), 3)
            gyro += self._gyro_bias + self._rng.normal(0.0, config.gyro_noise_std, 3)
            magnetic += self._rng.normal(
                0.0, config.magnetic_direction_std * np.linalg.norm(magnetic), 3
            )
            if sun is not None:
                sun += self._rng.normal(0.0, config.sun_direction_std, 3)
        if sun is not None:
            sun = sun / np.linalg.norm(sun)
        star_tracker = None
        if self._star_tracker_rng is not None:
            # Model the solved attitude, with independent small rotations about body axes.
            star_tracker = normalize_quaternion(q_true)
            if config.enabled:
                rotation_error = self._star_tracker_rng.normal(0.0, config.star_tracker_noise_rad, 3)
                star_tracker = quaternion_multiply(star_tracker, rotation_vector_to_quaternion(rotation_error))
        return SensorMeasurement(gyro=gyro, magnetic=magnetic, sun=sun, star_tracker=star_tracker)
