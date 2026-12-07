"""Magnetic detumbling, quaternion pointing, and fault-tolerant actuators."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_continuous_are
from scipy.optimize import lsq_linear

from .math_utils import quaternion_error, quaternion_to_dcm

Vector = NDArray[np.float64]
Matrix = NDArray[np.float64]
Mask = NDArray[np.bool_]
_RAD_S_PER_RPM = 2.0 * np.pi / 60.0
_TRANSVERSE_AXIS = np.sqrt(2.0 / 3.0)
_PYRAMID_AXIS = np.sqrt(1.0 / 3.0)
WHEEL_AXES = np.array([
    [_TRANSVERSE_AXIS, 0.0, -_TRANSVERSE_AXIS, 0.0],
    [0.0, _TRANSVERSE_AXIS, 0.0, -_TRANSVERSE_AXIS],
    [_PYRAMID_AXIS, _PYRAMID_AXIS, _PYRAMID_AXIS, _PYRAMID_AXIS],
])
WHEEL_AXES.setflags(write=False)


class ControlMode(str, Enum):
    """Available closed-loop attitude modes."""

    BDOT = "BDOT"
    POINTING = "POINTING"
    FAULT_RECOVERY = "FAULT_RECOVERY"


@dataclass(frozen=True)
class ControllerConfig:
    """Actuator limits and tuning in SI units, with wheel speed specified in RPM.

    A B-dot gain of None selects a fixed gain from the spacecraft's largest
    principal moment. Set a numeric gain to override that calibration.
    """

    max_dipole: float = 0.8
    max_wheel_torque: float = 0.0025
    max_wheel_rpm: float = 6500.0
    wheel_inertia: float = 2e-5
    bdot_gain: float | None = None
    lqr_frequency: float = 0.40
    slew_frequency: float = 0.32
    dump_gain: float = 0.01
    dump_threshold_fraction: float = 0.60
    wheel_efficiency: float = 0.70
    magnetorquer_full_coil_watts: float = 0.35
    enable_momentum_unloading: bool = True

    def __post_init__(self) -> None:
        """Check physical actuator limits and gain ranges."""
        positive = (
            self.max_wheel_torque, self.max_wheel_rpm, self.wheel_inertia,
            self.lqr_frequency, self.slew_frequency,
        )
        nonnegative = (
            self.max_dipole, self.dump_gain, self.magnetorquer_full_coil_watts,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("Wheel limits, inertia, and pointing frequencies must be finite and positive.")
        if any(not np.isfinite(value) or value < 0.0 for value in nonnegative):
            raise ValueError("Dipole, dump gain, and coil power must be finite and nonnegative.")
        if self.bdot_gain is not None and (not np.isfinite(self.bdot_gain) or self.bdot_gain < 0.0):
            raise ValueError("An explicit B-dot gain must be finite and nonnegative.")
        if not 0.0 <= self.dump_threshold_fraction <= 1.0:
            raise ValueError("The unloading threshold must lie in [0, 1].")
        if not 0.0 < self.wheel_efficiency <= 1.0:
            raise ValueError("Wheel efficiency must lie in (0, 1].")


@dataclass(frozen=True)
class ControlOutput:
    """Start-of-step torque (N m), wheel momentum (N m s), and end RPM.

    Wheel power is mean absolute rotor mechanical power in W. Actuator power
    includes drive efficiency and the modeled electrical power of the coils.
    """

    torque: Vector
    wheel_rpm: Vector
    wheel_torque: Vector
    wheel_reaction_torque: Vector
    wheel_momentum: Vector
    magnetic_dipole: Vector
    magnetic_torque: Vector
    wheel_failed: Mask
    wheel_power: float
    actuator_power: float


@lru_cache(maxsize=16)
def _pointing_gain(frequency: float) -> Matrix:
    """Solve the near-target continuous LQR in angular acceleration coordinates."""
    zero = np.zeros((3, 3))
    identity = np.eye(3)
    dynamics = np.block([[zero, identity], [zero, zero]])
    actuation = np.vstack((zero, identity))
    cost = np.diag([frequency**4] * 3 + [2.0 * frequency**2] * 3)
    riccati = solve_continuous_are(dynamics, actuation, cost, identity)
    gain = actuation.T @ riccati
    gain.setflags(write=False)
    return gain


class ADCSController:
    """Command an orthogonal magnetorquer triad and a four-wheel pyramid."""

    def __init__(
        self,
        inertia: Matrix,
        mode: ControlMode,
        config: ControllerConfig = ControllerConfig(),
    ) -> None:
        self.mode = ControlMode(mode)
        self.config = config
        self._inertia = np.array(inertia, dtype=float, copy=True)
        # An oversized gain on the lighter spacecraft makes residual spin
        # follow the changing field direction, slowing its eventual decay.
        largest_moment = np.linalg.eigvalsh(self._inertia)[-1]
        self._bdot_gain = (
            float(np.interp(largest_moment, [0.003, 0.045], [8e3, 2e5]))
            if config.bdot_gain is None else config.bdot_gain
        )
        self._wheel_speed = np.zeros(4)
        self._wheel_failed = np.zeros(4, dtype=bool)
        self._maximum_speed = config.max_wheel_rpm * _RAD_S_PER_RPM
        self._axes = WHEEL_AXES
        self._allocation = np.linalg.pinv(-self._axes)

    @property
    def wheel_rpm(self) -> Vector:
        """Return the signed wheel speeds in RPM."""
        return self._wheel_speed / _RAD_S_PER_RPM

    @property
    def wheel_failed(self) -> Mask:
        """Return a copy of the latched motor failure flags."""
        return self._wheel_failed.copy()

    def fail_wheel(self, index: int = 0) -> None:
        """Disable a motor while retaining its rotor speed and rebuild allocation."""
        if not 0 <= index < len(self._wheel_failed):
            raise ValueError("Wheel index must be between 0 and 3.")
        self._wheel_failed[index] = True
        self._axes = WHEEL_AXES[:, ~self._wheel_failed]
        self._allocation = np.linalg.pinv(-self._axes)

    def _limit_dipole(self, dipole: Vector) -> Vector:
        """Respect the per-coil saturation limit while preserving dipole direction."""
        maximum = np.max(np.abs(dipole))
        if maximum > self.config.max_dipole:
            return dipole * (self.config.max_dipole / maximum)
        return dipole

    def _dump_dipole(self, magnetic_body: Vector) -> Vector:
        """Request external torque that unloads excess healthy wheel momentum."""
        if not self.config.enable_momentum_unloading:
            return np.zeros(3)
        healthy_speed = self._wheel_speed[~self._wheel_failed]
        field_squared = float(magnetic_body @ magnetic_body)
        threshold = self.config.dump_threshold_fraction * self._maximum_speed
        healthy_peak = np.max(np.abs(healthy_speed), initial=0.0)
        if healthy_peak <= threshold or field_squared == 0.0:
            return np.zeros(3)
        excess_fraction = (healthy_peak - threshold) / healthy_peak
        healthy_momentum = self.config.wheel_inertia * (self._axes @ healthy_speed)
        dump_torque = -self.config.dump_gain * excess_fraction * healthy_momentum
        return self._limit_dipole(np.cross(magnetic_body, dump_torque) / field_squared)

    def _pointing_torque(
        self,
        q: Vector,
        omega: Vector,
        target: Vector,
        target_omega_inertial: Vector | None,
    ) -> Vector:
        """Blend large-angle quaternion PD with local LQR and rate feed-forward."""
        error = quaternion_error(target, q)
        half_sine = np.linalg.norm(error[1:])
        angle = 2.0 * np.arctan2(half_sine, error[0])
        rotation = 2.0 * error[1:] if half_sine < 1e-10 else (angle / half_sine) * error[1:]
        target_rate = np.zeros(3)
        if target_omega_inertial is not None:
            target_rate = quaternion_to_dcm(q).T @ target_omega_inertial
        relative_rate = omega - target_rate

        gain = _pointing_gain(self.config.lqr_frequency)
        local = gain @ np.concatenate((rotation, -relative_rate))
        slew = (
            self.config.slew_frequency**2 * rotation
            - 2.0 * self.config.slew_frequency * relative_rate
        )
        blend = np.clip((angle - np.deg2rad(15.0)) / np.deg2rad(20.0), 0.0, 1.0)
        acceleration = (1.0 - blend) * local + blend * slew - np.cross(omega, target_rate)
        return self._inertia @ acceleration + np.cross(omega, self._inertia @ omega)

    def _advance_wheels(self, desired_torque: Vector, previous: Vector, dt: float) -> Vector:
        """Allocate motor torques and integrate wheel speeds under hard bounds."""
        healthy = ~self._wheel_failed
        previous_healthy = previous[healthy]
        if previous_healthy.size:
            config = self.config
            lower = np.maximum(
                -config.max_wheel_torque, (-self._maximum_speed - previous_healthy) * config.wheel_inertia / dt,
            )
            upper = np.minimum(
                config.max_wheel_torque, (self._maximum_speed - previous_healthy) * config.wheel_inertia / dt,
            )
            motor = self._allocation @ desired_torque
            if np.any(motor < lower) or np.any(motor > upper):
                motor = lsq_linear(-self._axes, desired_torque, bounds=(lower, upper), method="bvls").x
            self._wheel_speed[healthy] = np.clip(
                previous_healthy + (dt / config.wheel_inertia) * motor,
                -self._maximum_speed,
                self._maximum_speed,
            )
        return self.config.wheel_inertia * (self._wheel_speed - previous) / dt

    def step(
        self,
        q_hat: Vector,
        omega_hat: Vector,
        target_q: Vector,
        magnetic_body: Vector,
        dt: float,
        target_omega_inertial: Vector | None = None,
    ) -> ControlOutput:
        """Hold actuator commands over dt seconds and return the end-of-step wheel state."""
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("Actuator interval must be finite and positive.")
        previous_speed = self._wheel_speed.copy()
        wheel_momentum = self.config.wheel_inertia * (WHEEL_AXES @ previous_speed)
        wheel_torque = np.zeros(4)
        if self.mode is ControlMode.BDOT:
            # The rotational part of B_dot is -omega x B. The dipole is -k B_dot.
            dipole = self._limit_dipole(self._bdot_gain * np.cross(omega_hat, magnetic_body))
            magnetic_torque = np.cross(dipole, magnetic_body)
        else:
            dipole = self._dump_dipole(magnetic_body)
            magnetic_torque = np.cross(dipole, magnetic_body)
            target_torque = self._pointing_torque(q_hat, omega_hat, target_q, target_omega_inertial)
            desired_wheel_torque = target_torque - magnetic_torque + np.cross(omega_hat, wheel_momentum)
            wheel_torque = self._advance_wheels(desired_wheel_torque, previous_speed, dt)

        average_speed = 0.5 * (np.abs(previous_speed) + np.abs(self._wheel_speed))
        reversals = previous_speed * self._wheel_speed < 0.0
        if np.any(reversals):
            start, end = previous_speed[reversals], self._wheel_speed[reversals]
            average_speed[reversals] = (start**2 + end**2) / (2.0 * np.abs(end - start))
        wheel_reaction = -WHEEL_AXES @ wheel_torque
        wheel_power = float(np.sum(np.abs(wheel_torque * average_speed)))
        coil_power = 0.0
        if self.config.max_dipole > 0.0:
            coil_power = self.config.magnetorquer_full_coil_watts * float(dipole @ dipole) / self.config.max_dipole**2
        return ControlOutput(
            torque=wheel_reaction + magnetic_torque - np.cross(omega_hat, wheel_momentum),
            wheel_rpm=self.wheel_rpm,
            wheel_torque=wheel_torque,
            wheel_reaction_torque=wheel_reaction,
            wheel_momentum=wheel_momentum,
            magnetic_dipole=dipole,
            magnetic_torque=magnetic_torque,
            wheel_failed=self.wheel_failed,
            wheel_power=wheel_power,
            actuator_power=wheel_power / self.config.wheel_efficiency + coil_power,
        )
