"""Coupled Earth-centered orbital and rigid-body attitude dynamics in SI units."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import cos, exp, isfinite, radians, sin, sqrt
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from .math_utils import (
    FloatArray,
    dcm_to_quaternion,
    normalize_quaternion,
    quaternion_to_dcm,
)

EARTH_RADIUS = 6_378_137.0
EARTH_MU = 3.986004418e14
EARTH_SPIN = 7.292115e-5
REFERENCE_ALTITUDE = 500_000.0
EARTH_EQUATOR_FIELD = 3.12e-5
_REFERENCE_RESIDUAL_DIPOLE = (0.010, -0.006, 0.008)  # A·m², 3U
_REFERENCE_PRESSURE_OFFSET = (0.006, -0.004, 0.012)  # m, 3U


@dataclass(frozen=True)
class CubeSat:
    """Spacecraft mass properties and body-frame rectangular dimensions."""

    dimensions: tuple[float, float, float]
    mass: float
    inertia: FloatArray

    def __post_init__(self) -> None:
        """Validate the mass properties and protect the stored inertia tensor."""
        inertia = np.array(self.inertia, dtype=np.float64, copy=True)
        if len(self.dimensions) != 3 or not all(
            isfinite(length) and length > 0.0 for length in self.dimensions
        ):
            raise ValueError("Three positive dimensions are required")
        if not isfinite(self.mass) or self.mass <= 0.0:
            raise ValueError("Mass must be positive and finite")
        if (
            inertia.shape != (3, 3)
            or not np.isfinite(inertia).all()
            or not np.allclose(inertia, inertia.T, rtol=1e-12, atol=1e-15)
            or np.min(np.linalg.eigvalsh(inertia)) <= 0.0
        ):
            raise ValueError("Inertia must be a finite symmetric positive-definite 3×3 tensor")
        inertia.setflags(write=False)
        object.__setattr__(self, "inertia", inertia)


FORM_FACTORS: Mapping[str, CubeSat] = MappingProxyType({
    "1U": CubeSat((0.10, 0.10, 0.1135), 1.5, np.diag([0.0028, 0.0030, 0.0025])),
    "3U": CubeSat(
        (0.10, 0.10, 0.3405),
        4.0,
        np.array([
            [0.039, -0.0012, 0.00036],
            [-0.0012, 0.045, -0.00028],
            [0.00036, -0.00028, 0.0068],
        ]),
    ),
    "6U": CubeSat((0.10, 0.20, 0.3405), 8.0, np.diag([0.105, 0.084, 0.033])),
})


def cube_sat(form_factor: str, *, inertia: ArrayLike | None = None) -> CubeSat:
    """Look up a spacecraft preset, optionally replacing its body inertia."""
    try:
        preset = FORM_FACTORS[form_factor]
    except KeyError as exc:
        raise ValueError(f"Unknown CubeSat form factor: {form_factor!r}") from exc
    if inertia is None:
        return preset
    return CubeSat(preset.dimensions, preset.mass, np.asarray(inertia, dtype=np.float64))


def _cross(a: FloatArray, b: FloatArray) -> FloatArray:
    """Evaluate the cross product of exactly two 3-vectors in the RK4 loop."""
    ax, ay, az = a
    bx, by, bz = b
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx])


def _rk4(
    state: FloatArray, derivative: Callable[[float, FloatArray], FloatArray], dt: float
) -> FloatArray:
    """Advance a state with classical fourth-order Runge-Kutta."""
    if not isfinite(dt) or dt <= 0.0:
        raise ValueError("The integration time step must be positive and finite")
    half_step = dt / 2.0
    k1 = derivative(0.0, state)
    k2 = derivative(half_step, state + half_step * k1)
    k3 = derivative(half_step, state + half_step * k2)
    k4 = derivative(dt, state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)


def _rotation_derivative(
    q: FloatArray,
    omega: FloatArray,
    inertia: FloatArray,
    inverse_inertia: FloatArray,
    torque: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate quaternion kinematics and Euler's equations in the body frame."""
    w, x, y, z = q
    wx, wy, wz = omega
    q_dot = 0.5 * np.array([
        -x * wx - y * wy - z * wz,
        w * wx + y * wz - z * wy,
        w * wy - x * wz + z * wx,
        w * wz + x * wy - y * wx,
    ])
    omega_dot = inverse_inertia @ (torque - _cross(omega, inertia @ omega))
    return q_dot, omega_dot


def rk4_step(
    q: ArrayLike, omega: ArrayLike, inertia: ArrayLike, torque: ArrayLike, dt: float
) -> tuple[FloatArray, FloatArray]:
    """Advance attitude and body rate under a constant body torque."""
    matrix = np.asarray(inertia, dtype=np.float64)
    inverse = np.linalg.inv(matrix)
    applied_torque = np.asarray(torque, dtype=np.float64)

    def derivative(_elapsed: float, state: FloatArray) -> FloatArray:
        q_dot, omega_dot = _rotation_derivative(
            state[:4], state[4:], matrix, inverse, applied_torque
        )
        return np.concatenate((q_dot, omega_dot))

    state = np.concatenate((np.asarray(q, dtype=np.float64), omega))
    updated = _rk4(state, derivative, dt)
    return normalize_quaternion(updated[:4]), updated[4:]


def initial_orbit(
    altitude_m: float = REFERENCE_ALTITUDE, inclination_rad: float = radians(51.6)
) -> tuple[FloatArray, FloatArray]:
    """Return an ECI position and velocity for a circular ascending-node start."""
    if not isfinite(altitude_m) or altitude_m <= 0.0:
        raise ValueError("Orbit altitude must be positive and finite")
    if not isfinite(inclination_rad) or not 0.0 <= inclination_rad <= np.pi:
        raise ValueError("Orbit inclination must be between 0 and pi radians")
    radius = EARTH_RADIUS + altitude_m
    speed = sqrt(EARTH_MU / radius)
    position = np.array([radius, 0.0, 0.0])
    velocity = speed * np.array([0.0, cos(inclination_rad), sin(inclination_rad)])
    return position, velocity


def nadir_attitude(position: FloatArray, velocity: FloatArray) -> FloatArray:
    """Return an attitude with body +Z pointing down and +X along track."""
    down = -position / sqrt(position @ position)
    normal = _cross(down, velocity)
    cross_track = normal / sqrt(normal @ normal)
    along_track = _cross(cross_track, down)
    return dcm_to_quaternion(np.column_stack((along_track, cross_track, down)))


def _normalize_sun_direction(sun_direction: ArrayLike) -> FloatArray:
    """Validate and normalize an inertial Sun direction."""
    sun = np.asarray(sun_direction, dtype=np.float64)
    magnitude = np.linalg.norm(sun)
    if sun.shape != (3,) or not isfinite(magnitude) or magnitude == 0.0:
        raise ValueError("Sun direction must be a finite nonzero 3-vector")
    return sun / magnitude


def sun_pointing_attitude(sun_direction: ArrayLike) -> FloatArray:
    """Point body +Z along the Sun with roll referenced to inertial +X or +Y."""
    sun = _normalize_sun_direction(sun_direction)
    # Project an inertial reference onto the plane normal to the boresight.
    axis = 0 if abs(sun[0]) < 0.95 else 1
    transverse = np.eye(3)[axis] - sun[axis] * sun
    body_x = transverse / np.linalg.norm(transverse)
    body_y = _cross(sun, body_x)
    return dcm_to_quaternion(np.column_stack((body_x, body_y, sun)))


@dataclass(frozen=True)
class EnvironmentSample:
    """Inertial references, body torques, and local pointing geometry."""

    magnetic_field: FloatArray
    sun_direction: FloatArray
    sun_visible: bool
    gravity_gradient: FloatArray
    magnetic_dipole: FloatArray
    aerodynamic_drag: FloatArray
    nadir_attitude: FloatArray
    orbital_rate: FloatArray

    @property
    def total_torque(self) -> FloatArray:
        """Return the total environmental body torque in N·m."""
        return self.gravity_gradient + self.magnetic_dipole + self.aerodynamic_drag


@dataclass(frozen=True)
class Environment:
    """Two-body Earth gravity, tilted dipole field, and rotating neutral air.

    By default the body residual dipole scales with bus volume and the
    center-of-pressure offset with body dimensions. The reference parameters
    describe a nominal 3U bus. Supply either vector to override its scaling.
    """

    satellite: CubeSat
    density_500km: float = 5.0e-13
    density_scale_height: float = 60_000.0
    drag_coefficient: float = 2.2
    residual_dipole: tuple[float, float, float] | None = None
    center_of_pressure: tuple[float, float, float] | None = None
    sun_direction: tuple[float, float, float] = (0.77, 0.55, 0.32)
    _unit_sun: FloatArray = field(init=False, repr=False)
    _dipole_axis: FloatArray = field(init=False, repr=False)
    _residual_dipole: FloatArray = field(init=False, repr=False)
    _pressure_offset: FloatArray = field(init=False, repr=False)
    _face_areas: FloatArray = field(init=False, repr=False)
    _inverse_inertia: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate and cache environment parameters shared by RK4 stages."""
        if not all(
            isfinite(value) and value >= 0.0
            for value in (self.density_500km, self.drag_coefficient)
        ):
            raise ValueError("Density and drag coefficient must be finite and nonnegative")
        if not isfinite(self.density_scale_height) or self.density_scale_height <= 0.0:
            raise ValueError("Atmospheric scale height must be positive and finite")
        sun = _normalize_sun_direction(self.sun_direction)
        size_ratios = np.asarray(self.satellite.dimensions) / FORM_FACTORS["3U"].dimensions
        residual = (
            np.asarray(_REFERENCE_RESIDUAL_DIPOLE) * size_ratios.prod()
            if self.residual_dipole is None else np.array(self.residual_dipole, dtype=np.float64)
        )
        offset = (
            np.asarray(_REFERENCE_PRESSURE_OFFSET) * size_ratios
            if self.center_of_pressure is None else np.array(self.center_of_pressure, dtype=np.float64)
        )
        if any(v.shape != (3,) or not np.isfinite(v).all() for v in (residual, offset)):
            raise ValueError("Residual dipole and pressure offset must be finite 3-vectors")
        x, y, z = self.satellite.dimensions
        tilt = radians(11.0)
        object.__setattr__(self, "_unit_sun", sun)
        object.__setattr__(self, "_dipole_axis", np.array([sin(tilt), 0.0, -cos(tilt)]))
        object.__setattr__(self, "_residual_dipole", residual)
        object.__setattr__(self, "_pressure_offset", offset)
        object.__setattr__(self, "_face_areas", np.array([y * z, x * z, x * y]))
        object.__setattr__(self, "_inverse_inertia", np.linalg.inv(self.satellite.inertia))

    def _magnetic_field(self, radial: FloatArray, radius: float) -> FloatArray:
        """Evaluate the centered dipole field in the inertial frame in tesla."""
        scale = EARTH_EQUATOR_FIELD * (EARTH_RADIUS / radius) ** 3
        return scale * (3.0 * (self._dipole_axis @ radial) * radial - self._dipole_axis)

    def references(self, position: FloatArray) -> tuple[FloatArray, FloatArray, bool]:
        """Return inertial magnetic and Sun vectors and cylindrical eclipse status."""
        radius = sqrt(position @ position)
        field = self._magnetic_field(position / radius, radius)
        sun_distance = float(position @ self._unit_sun)
        shadow_radius_squared = radius * radius - sun_distance * sun_distance
        visible = sun_distance >= 0.0 or shadow_radius_squared > EARTH_RADIUS**2
        return field, self._unit_sun.copy(), visible

    def _loads(
        self,
        position: FloatArray,
        velocity: FloatArray,
        body_from_inertial: FloatArray,
        radius: float,
        magnetic_field: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Resolve aerodynamic force and environmental torques in body axes."""
        radial_body = body_from_inertial @ (position / radius)
        gravity_gradient = (3.0 * EARTH_MU / radius**3) * _cross(
            radial_body, self.satellite.inertia @ radial_body
        )
        magnetic_dipole = _cross(self._residual_dipole, body_from_inertial @ magnetic_field)
        air_velocity = EARTH_SPIN * np.array([-position[1], position[0], 0.0])
        relative_body = body_from_inertial @ (velocity - air_velocity)
        # A_proj * speed equals the areas dotted with absolute velocity components.
        projected_area_speed = self._face_areas @ np.abs(relative_body)
        altitude = radius - EARTH_RADIUS
        density = self.density_500km * exp(
            (REFERENCE_ALTITUDE - altitude) / self.density_scale_height
        )
        force_body = (-0.5 * density * self.drag_coefficient * projected_area_speed) * relative_body
        aerodynamic_drag = _cross(self._pressure_offset, force_body)
        return body_from_inertial.T @ force_body, gravity_gradient, magnetic_dipole, aerodynamic_drag

    def sample(
        self,
        position: FloatArray,
        velocity: FloatArray,
        q: FloatArray,
        *,
        include_disturbances: bool = True,
    ) -> EnvironmentSample:
        """Sample the references and three body disturbance components."""
        magnetic_field, sun_direction, sun_visible = self.references(position)
        radius_squared = float(position @ position)
        if include_disturbances:
            _, gravity_gradient, magnetic_dipole, aerodynamic_drag = self._loads(
                position, velocity, quaternion_to_dcm(q).T, sqrt(radius_squared), magnetic_field
            )
        else:
            gravity_gradient, magnetic_dipole, aerodynamic_drag = np.zeros((3, 3))
        return EnvironmentSample(
            magnetic_field=magnetic_field,
            sun_direction=sun_direction,
            sun_visible=sun_visible,
            gravity_gradient=gravity_gradient,
            magnetic_dipole=magnetic_dipole,
            aerodynamic_drag=aerodynamic_drag,
            nadir_attitude=nadir_attitude(position, velocity),
            orbital_rate=_cross(position, velocity) / radius_squared,
        )

    def step(
        self,
        position: FloatArray,
        velocity: FloatArray,
        q: FloatArray,
        omega: FloatArray,
        control_torque: FloatArray,
        dt: float,
        *,
        include_disturbances: bool = True,
        magnetic_dipole: FloatArray | None = None,
        wheel_momentum: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Advance the six physical degrees of freedom with coupled RK4.

        Magnetic dipole and direct body torque are held over the step. When
        wheel momentum is provided, it is the initial body-frame rotor momentum
        and the direct body torque is the reaction to its rate of change.
        """
        inertia = self.satellite.inertia

        def derivative(elapsed: float, state: FloatArray) -> FloatArray:
            radius_vector, speed = state[:3], state[3:6]
            orientation, body_rate = state[6:10], state[10:]
            radius = sqrt(radius_vector @ radius_vector)
            acceleration = (-EARTH_MU / radius**3) * radius_vector
            torque = control_torque
            if include_disturbances or magnetic_dipole is not None:
                field = self._magnetic_field(radius_vector / radius, radius)
                body_from_inertial = quaternion_to_dcm(orientation).T
                if include_disturbances:
                    force, gravity_gradient, residual_torque, aerodynamic_drag = self._loads(
                        radius_vector, speed, body_from_inertial, radius, field
                    )
                    acceleration = acceleration + force / self.satellite.mass
                    torque = torque + gravity_gradient + residual_torque + aerodynamic_drag
                if magnetic_dipole is not None:
                    torque = torque + _cross(magnetic_dipole, body_from_inertial @ field)
            if wheel_momentum is not None:
                momentum = wheel_momentum - elapsed * control_torque
                torque = torque - _cross(body_rate, momentum)
            q_dot, omega_dot = _rotation_derivative(
                orientation, body_rate, inertia, self._inverse_inertia, torque
            )
            return np.concatenate((speed, acceleration, q_dot, omega_dot))

        state = np.concatenate((position, velocity, q, omega))
        updated = _rk4(state, derivative, dt)
        return updated[:3], updated[3:6], normalize_quaternion(updated[6:10]), updated[10:]
