"""A multiplicative extended Kalman filter with a local attitude error state."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .math_utils import (
    normalize_quaternion,
    quaternion_angle,
    quaternion_error,
    quaternion_multiply,
    quaternion_to_dcm,
    rotation_vector_to_quaternion,
)
from .sensors import SensorConfig, SensorMeasurement

Vector = NDArray[np.float64]
Matrix = NDArray[np.float64]
_I3 = np.eye(3)
_I6 = np.eye(6)


def _skew(vector: Vector) -> Matrix:
    """Return the cross-product operator for a 3-vector."""
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


class MEKF:
    """Estimate a body-to-inertial quaternion and body-frame gyro bias."""

    def __init__(
        self,
        q_initial: Vector,
        sensor_config: SensorConfig = SensorConfig(),
        bias_initial: Vector | None = None,
    ) -> None:
        self.q = normalize_quaternion(q_initial)
        self.bias = np.zeros(3) if bias_initial is None else np.asarray(bias_initial, dtype=float).copy()
        self._sensor_config = sensor_config
        attitude_std = np.deg2rad(20.0)
        bias_std = max(np.deg2rad(0.5), sensor_config.initial_gyro_bias_std)
        self.covariance = np.diag([attitude_std**2] * 3 + [bias_std**2] * 3)

    def predict(self, gyro: Vector, dt: float) -> None:
        """Integrate the bias-corrected gyro and propagate the 6x6 covariance."""
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("MEKF prediction interval must be finite and positive.")
        rotation = (gyro - self.bias) * dt
        increment = rotation_vector_to_quaternion(rotation)
        self.q = normalize_quaternion(quaternion_multiply(self.q, increment))

        # Integrate exp(-[omega]x * s) on the bias-to-attitude block of Phi.
        angle = np.linalg.norm(rotation)
        cross = _skew(rotation)
        if angle < 1e-3:
            cos_term = 0.5 - angle**2 / 24.0
            sin_term = 1.0 / 6.0 - angle**2 / 120.0
        else:
            cos_term = (1.0 - np.cos(angle)) / angle**2
            sin_term = (angle - np.sin(angle)) / angle**3
        transition = _I6.copy()
        transition[:3, :3] = quaternion_to_dcm(increment).T
        transition[:3, 3:] = -dt * (_I3 - cos_term * cross + sin_term * (cross @ cross))

        # The gyro noise is per sample. Bias random walk is a continuous density.
        gyro_variance = (self._sensor_config.gyro_noise_std * dt) ** 2
        bias_variance = self._sensor_config.gyro_bias_walk**2
        process = np.empty((6, 6))
        process[:3, :3] = (gyro_variance + bias_variance * dt**3 / 3.0) * _I3
        process[:3, 3:] = process[3:, :3] = -0.5 * bias_variance * dt**2 * _I3
        process[3:, 3:] = bias_variance * dt * _I3
        self.covariance = transition @ self.covariance @ transition.T + process

    def update(
        self,
        measurement: SensorMeasurement,
        magnetic_i: Vector,
        sun_i: Vector | None,
    ) -> Vector:
        """Correct attitude using available vector and star tracker measurements."""
        inertial_to_body = quaternion_to_dcm(self.q).T
        config = self._sensor_config
        observations = (
            (measurement.magnetic, magnetic_i, config.magnetic_direction_std),
            (measurement.sun, sun_i, config.sun_direction_std),
        )
        residuals: list[Vector] = []
        jacobians: list[Matrix] = []
        variances: list[float] = []
        for measured, reference, noise in observations:
            if measured is None or reference is None:
                continue
            measured_length = np.linalg.norm(measured)
            reference_length = np.linalg.norm(reference)
            if measured_length == 0.0 or reference_length == 0.0:
                continue
            predicted = inertial_to_body @ (reference / reference_length)
            residuals.append(measured / measured_length - predicted)
            jacobian = np.zeros((3, 6))
            jacobian[:, :3] = _skew(predicted)
            jacobians.append(jacobian)
            variances.extend([max(noise, 1e-6) ** 2] * 3)
        if measurement.star_tracker is not None:
            # The shortest attitude difference is in the filter's right-local coordinates.
            innovation = quaternion_error(measurement.star_tracker, self.q)
            half_sine = float(np.linalg.norm(innovation[1:]))
            angle_scale = quaternion_angle(innovation) / half_sine if half_sine > 1e-8 else 2.0
            residuals.append(angle_scale * innovation[1:])
            jacobians.append(np.eye(3, 6))
            variances.extend([max(config.star_tracker_noise_rad, 1e-6) ** 2] * 3)
        if residuals:
            self._correct(np.concatenate(residuals), np.vstack(jacobians), np.diag(variances))
        return self.q.copy()

    def _correct(self, residual: Vector, jacobian: Matrix, noise: Matrix) -> None:
        """Inject the local correction and transfer covariance to the new nominal frame."""
        covariance_projection = self.covariance @ jacobian.T
        innovation = jacobian @ covariance_projection + noise
        gain = np.linalg.solve(innovation, covariance_projection.T).T
        correction = gain @ residual
        self.q = normalize_quaternion(
            quaternion_multiply(self.q, rotation_vector_to_quaternion(correction[:3]))
        )
        self.bias += correction[3:]

        joseph = _I6 - gain @ jacobian
        covariance = joseph @ self.covariance @ joseph.T + gain @ noise @ gain.T
        reset = _I6.copy()
        reset[:3, :3] -= 0.5 * _skew(correction[:3])
        covariance = reset @ covariance @ reset.T
        self.covariance = 0.5 * (covariance + covariance.T)

    def step(
        self,
        measurement: SensorMeasurement,
        magnetic_i: Vector,
        sun_i: Vector | None,
        dt: float,
        *,
        gyro_for_prediction: Vector | None = None,
    ) -> Vector:
        """Propagate over one elapsed interval and correct with its endpoint observations."""
        self.predict(measurement.gyro if gyro_for_prediction is None else gyro_for_prediction, dt)
        return self.update(measurement, magnetic_i, sun_i)
