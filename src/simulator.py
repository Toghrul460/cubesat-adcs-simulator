"""Run seeded closed-loop ADCS missions and summarize Monte Carlo dispersion."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from src.controller import ADCSController, ControllerConfig, ControlMode, ControlOutput
from src.dynamics import Environment, EnvironmentSample, cube_sat, initial_orbit, sun_pointing_attitude
from src.estimator import MEKF
from src.math_utils import euler_to_quaternion, quaternion_multiply, quaternion_to_dcm
from src.sensors import SensorConfig, SensorSuite


Vector = NDArray[np.float64]
Angles = tuple[float, float, float]
ReferenceFrame = Literal["nadir", "inertial", "sun"]
POINTING_LIMIT_DEG = 0.5
DETUMBLE_LIMIT_DEG_S = 0.5
SETTLING_HOLD_S = 5.0
STEADY_STATE_WINDOW_S = 10.0


@dataclass(frozen=True)
class SimulationConfig:
    """Initial conditions, reference frame, and hardware settings for one mission."""

    form_factor: str = "3U"
    mode: ControlMode = ControlMode.POINTING
    initial_rates_deg_s: Angles = (1.0, -0.5, 0.5)
    target_angles_deg: Angles = (0.0, 0.0, 60.0)
    duration_s: float = 90.0
    sensor_noise: bool = True
    inject_wheel_failure: bool = False
    reference_frame: ReferenceFrame = "nadir"
    dt_s: float = 0.25
    initial_attitude_deg: Angles = (0.0, 0.0, 0.0)
    initial_estimate_error_deg: Angles = (12.0, -8.0, 15.0)
    include_disturbances: bool = True
    inertia_kg_m2: tuple[Angles, Angles, Angles] | None = None
    seed: int = 42
    sensors: SensorConfig = field(default_factory=SensorConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)

    def __post_init__(self) -> None:
        """Reject invalid frames, rotation inputs, and integration steps."""
        cube_sat(self.form_factor, inertia=self.inertia_kg_m2)
        if not isinstance(self.mode, ControlMode):
            raise ValueError("mode must be a ControlMode value")
        if self.reference_frame not in ("nadir", "inertial", "sun"):
            raise ValueError("reference_frame must be 'nadir', 'inertial', or 'sun'")
        for angles in (
            self.initial_rates_deg_s,
            self.target_angles_deg,
            self.initial_attitude_deg,
            self.initial_estimate_error_deg,
        ):
            if np.shape(angles) != (3,) or not np.isfinite(angles).all():
                raise ValueError("Attitude and angular rate inputs require three finite values")
        if not np.isfinite(self.duration_s) or self.duration_s <= 0.0:
            raise ValueError("duration_s must be finite and positive")
        if not np.isfinite(self.dt_s) or not 0.0 < self.dt_s <= 0.5:
            raise ValueError("dt_s must be between 0 and 0.5 seconds")
        if self.mode is ControlMode.BDOT and self.inject_wheel_failure:
            raise ValueError("B-dot detumbling does not use reaction wheels")


@dataclass(frozen=True)
class MissionMetrics:
    """Summaries from truth telemetry and actuator energy estimates."""

    settling_time_s: float | None
    steady_state_error_deg: float
    peak_wheel_rpm: float
    control_energy_j: float
    fault_recovered: bool | None
    seed: int
    initial_rates_deg_s: Angles
    final_pointing_error_deg: float


@dataclass(frozen=True)
class SimulationResult:
    """Sample-aligned telemetry with SI dynamics, degree errors, and RPM speeds."""

    config: SimulationConfig
    times_s: Vector
    positions_m: Vector
    velocities_m_s: Vector
    attitudes: Vector
    estimated_attitudes: Vector
    target_attitudes: Vector
    body_rates_rad_s: Vector
    gyro_bias_rad_s: Vector
    estimated_gyro_bias_rad_s: Vector
    magnetic_fields: Vector
    sun_visible: NDArray[np.bool_]
    wheel_rpm: Vector
    wheel_motor_torques_nm: Vector
    magnetic_dipoles_am2: Vector
    control_torques_nm: Vector
    disturbance_torques_nm: Vector
    failed_wheels: NDArray[np.bool_]
    pointing_error_deg: Vector
    estimation_error_deg: Vector
    failure_time_s: float | None
    metrics: MissionMetrics


@dataclass(frozen=True)
class MonteCarloResult:
    """A reproducible collection of trial metrics and the pointing pass rate."""

    trials: tuple[MissionMetrics, ...]
    pass_rate: float


def _timeline(config: SimulationConfig, failure_time: float | None) -> Vector:
    """End exactly at duration and insert an exact sample at the fault event."""
    times = np.arange(0.0, config.duration_s, config.dt_s)
    times = times[times < config.duration_s - 1e-12]
    times = np.concatenate(([0.0], times[1:], [config.duration_s]))
    if failure_time is not None:
        nearest = int(np.argmin(np.abs(times - failure_time)))
        if 0 < nearest < len(times) - 1 and abs(times[nearest] - failure_time) < 1e-12:
            times[nearest] = failure_time
        else:
            times = np.insert(times, np.searchsorted(times, failure_time), failure_time)
    return times


def _target(
    config: SimulationConfig,
    environment: EnvironmentSample,
    offset: Vector,
) -> tuple[Vector, Vector | None]:
    """Return desired body attitude and inertial angular velocity of its frame."""
    if config.reference_frame != "nadir":
        return offset, None
    return quaternion_multiply(environment.nadir_attitude, offset), environment.orbital_rate


def _attitude_errors(target: Vector, actual: Vector) -> Vector:
    """Compute shortest rotation angle in degrees with precision near zero."""
    dots = np.einsum("ij,ij->i", target, actual)
    sign = np.where(dots < 0.0, -1.0, 1.0)[:, None]
    difference = np.linalg.norm(target - sign * actual, axis=1)
    total = np.linalg.norm(target + sign * actual, axis=1)
    return np.rad2deg(4.0 * np.arctan2(difference, total))


def _settling_time(times: Vector, signal: Vector, limit: float, start: float) -> float | None:
    """Find first sample of a terminal in-band interval at least five seconds long."""
    violations = np.flatnonzero((times < start) | (signal >= limit))
    first = int(violations[-1] + 1) if violations.size else 0
    if first == len(times) or times[-1] - times[first] < SETTLING_HOLD_S:
        return None
    return float(times[first])


def run_simulation(config: SimulationConfig = SimulationConfig()) -> SimulationResult:
    """Run dynamics, sensors, MEKF, guidance, and actuators on a shared clock."""
    fault_enabled = config.mode is ControlMode.FAULT_RECOVERY or config.inject_wheel_failure
    failure_time = config.duration_s / 2.0 if fault_enabled else None
    times = _timeline(config, failure_time)
    count = len(times)

    satellite = cube_sat(config.form_factor, inertia=config.inertia_kg_m2)
    environment = Environment(satellite)
    sensor_config = replace(config.sensors, enabled=config.sensor_noise)
    sensors = SensorSuite(sensor_config, np.random.default_rng(config.seed))
    control = ADCSController(satellite.inertia, config.mode, config.controller)
    target_offset = euler_to_quaternion(np.deg2rad(config.target_angles_deg))

    positions = np.empty((count, 3))
    velocities = np.empty((count, 3))
    attitudes = np.empty((count, 4))
    estimated = np.empty((count, 4))
    target = np.empty((count, 4))
    rates = np.empty((count, 3))
    true_biases = np.empty((count, 3))
    biases = np.empty((count, 3))
    fields = np.empty((count, 3))
    visible = np.empty(count, dtype=bool)
    rpm = np.empty((count, 4))
    wheel_torques = np.zeros((count, 4))
    dipoles = np.zeros((count, 3))
    torques = np.zeros((count, 3))
    disturbances = np.zeros((count, 3))
    failed = np.empty((count, 4), dtype=bool)

    r, v = initial_orbit()
    if config.reference_frame == "sun":
        _, sun_direction, _ = environment.references(r)
        target_offset = quaternion_multiply(sun_pointing_attitude(sun_direction), target_offset)
    q = euler_to_quaternion(np.deg2rad(config.initial_attitude_deg))
    if config.reference_frame == "nadir":
        nadir_at_start = environment.sample(r, v, q, include_disturbances=False).nadir_attitude
        q = quaternion_multiply(nadir_at_start, q)
    omega = np.deg2rad(config.initial_rates_deg_s)
    estimate_error = euler_to_quaternion(np.deg2rad(config.initial_estimate_error_deg))
    estimator = MEKF(quaternion_multiply(q, estimate_error), sensor_config)

    energy = 0.0
    previous_gyro: Vector | None = None
    output: ControlOutput | None = None
    for index, time in enumerate(times):
        sample = environment.sample(r, v, q, include_disturbances=config.include_disturbances)
        sun_reference = sample.sun_direction if sample.sun_visible else None
        step_from_previous = float(time - times[index - 1]) if index else 0.0
        readings = sensors.sample(q, omega, sample.magnetic_field, sun_reference, step_from_previous)
        if previous_gyro is None:
            estimator.update(readings, sample.magnetic_field, sun_reference)
        else:
            estimator.step(
                readings, sample.magnetic_field, sun_reference, step_from_previous,
                gyro_for_prediction=(previous_gyro + readings.gyro) / 2.0,
            )
        previous_gyro = readings.gyro

        if time == failure_time:
            control.fail_wheel(0)
        target_q, target_rate = _target(config, sample, target_offset)
        positions[index], velocities[index] = r, v
        attitudes[index], estimated[index], target[index] = q, estimator.q, target_q
        rates[index], true_biases[index], biases[index] = omega, sensors.gyro_bias, estimator.bias
        fields[index], visible[index] = sample.magnetic_field, sample.sun_visible
        rpm[index], failed[index] = control.wheel_rpm, control.wheel_failed
        disturbances[index] = sample.total_torque

        dt = float(times[index + 1] - time) if index < count - 1 else 0.0
        if dt > 0.0:
            output = control.step(
                estimator.q,
                readings.gyro - estimator.bias,
                target_q,
                readings.magnetic,
                dt,
                target_omega_inertial=target_rate,
            )
            wheel_momentum = output.wheel_momentum
        else:
            # Evaluate the held command at the final state without advancing the wheels.
            assert output is not None
            wheel_momentum = output.wheel_momentum - step_from_previous * output.wheel_reaction_torque
        wheel_torques[index] = output.wheel_torque
        dipoles[index] = output.magnetic_dipole
        true_field_body = quaternion_to_dcm(q).T @ sample.magnetic_field
        torques[index] = (
            output.wheel_reaction_torque
            + np.cross(output.magnetic_dipole, true_field_body)
            - np.cross(omega, wheel_momentum)
        )
        if dt == 0.0:
            break
        energy += output.actuator_power * dt
        r, v, q, omega = environment.step(
            r, v, q, omega, output.wheel_reaction_torque, dt,
            include_disturbances=config.include_disturbances,
            magnetic_dipole=output.magnetic_dipole,
            wheel_momentum=wheel_momentum,
        )

    pointing_error = _attitude_errors(target, attitudes)
    estimation_error = _attitude_errors(estimated, attitudes)
    if config.mode is ControlMode.BDOT:
        settling = _settling_time(times, np.rad2deg(np.linalg.norm(rates, axis=1)), DETUMBLE_LIMIT_DEG_S, 0.0)
    else:
        settling = _settling_time(times, pointing_error, POINTING_LIMIT_DEG, failure_time or 0.0)
    tail = times >= max(times[-1] - STEADY_STATE_WINDOW_S, failure_time or 0.0)
    metrics = MissionMetrics(
        settling_time_s=settling,
        steady_state_error_deg=float(np.sqrt(np.mean(np.square(pointing_error[tail])))),
        peak_wheel_rpm=float(np.max(np.abs(rpm))),
        control_energy_j=energy,
        fault_recovered=None if failure_time is None else settling is not None,
        seed=config.seed,
        initial_rates_deg_s=config.initial_rates_deg_s,
        final_pointing_error_deg=float(pointing_error[-1]),
    )
    return SimulationResult(
        config=config,
        times_s=times,
        positions_m=positions,
        velocities_m_s=velocities,
        attitudes=attitudes,
        estimated_attitudes=estimated,
        target_attitudes=target,
        body_rates_rad_s=rates,
        gyro_bias_rad_s=true_biases,
        estimated_gyro_bias_rad_s=biases,
        magnetic_fields=fields,
        sun_visible=visible,
        wheel_rpm=rpm,
        wheel_motor_torques_nm=wheel_torques,
        magnetic_dipoles_am2=dipoles,
        control_torques_nm=torques,
        disturbance_torques_nm=disturbances,
        failed_wheels=failed,
        pointing_error_deg=pointing_error,
        estimation_error_deg=estimation_error,
        failure_time_s=failure_time,
        metrics=metrics,
    )


def run_monte_carlo(
    config: SimulationConfig = SimulationConfig(),
    n_trials: int = 100,
    *,
    seed: int = 2026,
    progress: Callable[[int, int], None] | None = None,
) -> MonteCarloResult:
    """Randomize tumble directions and magnitudes up to the configured rate norm."""
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    rng = np.random.default_rng(seed)
    max_rate = float(np.linalg.norm(config.initial_rates_deg_s))
    trials: list[MissionMetrics] = []
    for index in range(n_trials):
        direction = rng.normal(size=3)
        rates = direction * (rng.uniform(0.0, max_rate) / np.linalg.norm(direction))
        trial = replace(
            config,
            initial_rates_deg_s=cast(Angles, tuple(rates.tolist())),
            seed=int(rng.integers(0, 2**32)),
        )
        trials.append(run_simulation(trial).metrics)
        if progress is not None:
            progress(index + 1, n_trials)
    passes = sum(trial.steady_state_error_deg < POINTING_LIMIT_DEG for trial in trials)
    return MonteCarloResult(tuple(trials), passes / n_trials)


def main() -> None:
    """Run the documented 3U pointing benchmark from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    result = run_monte_carlo(SimulationConfig(initial_rates_deg_s=(15.0, 0.0, 0.0)), args.trials, seed=args.seed)
    settled = [trial.settling_time_s for trial in result.trials if trial.settling_time_s is not None]
    print(f"3U / nadir pointing / {args.trials} trials / seed {args.seed}")
    print(f"Pointing pass rate: {result.pass_rate:.1%} | settled: {len(settled)}/{args.trials}")
    if settled:
        print(f"Settling time median / P95: {np.median(settled):.2f} / {np.percentile(settled, 95):.2f} s")
    errors = [trial.steady_state_error_deg for trial in result.trials]
    print(f"Steady-state RMS pointing error median / P95: {np.median(errors):.3f} / {np.percentile(errors, 95):.3f} deg")
    print(f"Peak wheel speed (largest trial peak): {max(trial.peak_wheel_rpm for trial in result.trials):.1f} RPM")
    print(f"Control energy (median trial): {np.median([trial.control_energy_j for trial in result.trials]):.3f} J")


if __name__ == "__main__":
    main()
