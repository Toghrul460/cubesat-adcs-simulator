"""Scalar-first Hamilton quaternions for active body-to-inertial rotations."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

FloatArray = NDArray[np.float64]


def quaternion_multiply(q: ArrayLike, p: ArrayLike) -> FloatArray:
    """Return the Hamilton product q ⊗ p, which applies p before q."""
    w, x, y, z = np.asarray(q, dtype=np.float64)
    a, b, c, d = np.asarray(p, dtype=np.float64)
    return np.array([
        w * a - x * b - y * c - z * d,
        w * b + x * a + y * d - z * c,
        w * c - x * d + y * a + z * b,
        w * d + x * c - y * b + z * a,
    ])


def quaternion_conjugate(q: ArrayLike) -> FloatArray:
    """Return the quaternion conjugate, the inverse for a unit quaternion."""
    w, x, y, z = np.asarray(q, dtype=np.float64)
    return np.array([w, -x, -y, -z])


def normalize_quaternion(q: ArrayLike) -> FloatArray:
    """Project a finite nonzero quaternion onto the unit 3-sphere."""
    values = np.asarray(q, dtype=np.float64)
    if values.shape != (4,):
        raise ValueError("A quaternion must have shape (4,)")
    scale = np.max(np.abs(values))
    if not np.isfinite(scale) or scale == 0.0:
        raise ValueError("A quaternion must be finite and nonzero")
    values = values / scale
    return values / np.sqrt(values @ values)


def quaternion_to_dcm(q: ArrayLike) -> FloatArray:
    """Return the DCM mapping body components to inertial components."""
    w, x, y, z = np.asarray(q, dtype=np.float64)
    norm_sq = w * w + x * x + y * y + z * z
    if not np.isfinite(norm_sq) or norm_sq < np.finfo(np.float64).tiny:
        w, x, y, z = normalize_quaternion(q)
        norm_sq = 1.0
    s = 2.0 / norm_sq
    return np.array([
        [1.0 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)],
        [s * (x * y + w * z), 1.0 - s * (x * x + z * z), s * (y * z - w * x)],
        [s * (x * z - w * y), s * (y * z + w * x), 1.0 - s * (x * x + y * y)],
    ])


def dcm_to_quaternion(dcm: ArrayLike) -> FloatArray:
    """Convert one proper rotation matrix to a scalar-first unit quaternion."""
    x, y, z, w = Rotation.from_matrix(np.asarray(dcm, dtype=np.float64)).as_quat()
    sign = 1.0 if w >= 0.0 else -1.0
    return sign * np.array([w, x, y, z])


def quaternion_error(target: ArrayLike, actual: ArrayLike) -> FloatArray:
    """Return the shortest body-frame rotation that takes actual to target."""
    error = normalize_quaternion(
        quaternion_multiply(quaternion_conjugate(actual), target)
    )
    return -error if error[0] < 0.0 else error


def quaternion_angle(q: ArrayLike) -> float:
    """Return the unsigned shortest rotation angle in radians."""
    w, x, y, z = np.asarray(q, dtype=np.float64)
    vector_norm = np.hypot(np.hypot(x, y), z)
    if vector_norm == 0.0 and w == 0.0:
        raise ValueError("The zero quaternion has no rotation angle")
    return float(2.0 * np.arctan2(vector_norm, abs(w)))


def euler_to_quaternion(angles_rad: ArrayLike) -> FloatArray:
    """Convert roll, pitch and yaw in radians using Rz(yaw) Ry(pitch) Rx(roll)."""
    roll, pitch, yaw = np.asarray(angles_rad, dtype=np.float64) * 0.5
    sr, sp, sy = np.sin([roll, pitch, yaw])
    cr, cp, cy = np.cos([roll, pitch, yaw])
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def quaternion_to_euler(q: ArrayLike) -> FloatArray:
    """Return roll, pitch and yaw in radians for display; yaw is zero at lock."""
    rotation = quaternion_to_dcm(q)
    cos_pitch = np.hypot(rotation[0, 0], rotation[1, 0])
    pitch = np.arctan2(-rotation[2, 0], cos_pitch)
    if cos_pitch < 1e-12:
        roll = np.arctan2(-rotation[1, 2], rotation[1, 1])
        return np.array([roll, pitch, 0.0])
    roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    return np.array([roll, pitch, yaw])


def rotation_vector_to_quaternion(rotvec: ArrayLike) -> FloatArray:
    """Convert an axis times angle in radians to a scalar-first quaternion."""
    vector = np.asarray(rotvec, dtype=np.float64)
    half_angle = np.sqrt(vector @ vector) * 0.5
    return np.r_[np.cos(half_angle), (0.5 * np.sinc(half_angle / np.pi)) * vector]
