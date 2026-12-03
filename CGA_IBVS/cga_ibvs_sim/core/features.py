"""CGA 解释平面与有符号极坐标直线特征。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .ga41 import PHI, pi_from_cga, raw_pi_jacobian_cga
from .se3 import skew

FOCAL_DEFAULT = 800.0


def project(Xc, focal: float = FOCAL_DEFAULT) -> np.ndarray:
    Xc = np.asarray(Xc, dtype=float)
    if Xc.shape != (3,) or not np.all(np.isfinite(Xc)):
        raise ValueError(f"Xc 必须是有限 3 向量，实际 {Xc}")
    if Xc[2] <= 1e-9:
        raise ValueError(f"线端点位于相机平面后方或过近，Z={Xc[2]}")
    return focal * Xc[:2] / Xc[2]


def line_moment(x1, x2) -> np.ndarray:
    x1 = np.asarray(x1, float)
    x2 = np.asarray(x2, float)
    return np.cross(x1, x2 - x1)


def raw_pi_jacobian(x1, x2) -> np.ndarray:
    """解释平面系数对相机体速度 [v; omega] 的雅可比。"""
    x1 = np.asarray(x1, float)
    x2 = np.asarray(x2, float)
    direction = x2 - x1
    moment = np.cross(x1, direction)
    return PHI.T @ np.hstack([skew(direction), skew(moment)])


def sign_align(pi: np.ndarray, pi_hat_star: np.ndarray):
    norm = float(np.linalg.norm(pi))
    if norm <= 1e-14:
        raise ValueError("退化解释平面：空间直线穿过相机光心")
    unit = pi / norm
    dot = float(pi_hat_star @ unit)
    sign = 1.0 if dot >= 0.0 else -1.0
    return sign * unit, sign, abs(dot)


def normalized_pi_jacobian(pi: np.ndarray, J_raw: np.ndarray, sign: float) -> np.ndarray:
    norm = float(np.linalg.norm(pi))
    unit = pi / norm
    return sign * (np.eye(5) - np.outer(unit, unit)) @ J_raw / norm


def projective_log(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    c = float(np.clip(y @ x, -1.0, 1.0))
    theta = math.acos(c)
    scale = 1.0 + theta * theta / 6.0 if theta < 1e-8 else theta / math.sin(theta)
    return scale * (x - c * y)


def d_projective_log(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    c = float(np.clip(y @ x, -1.0, 1.0))
    theta = math.acos(c)
    projector = np.eye(len(y)) - np.outer(y, y)
    if theta < 1e-5:
        t2 = theta * theta
        a = 1.0 + t2 / 6.0 + 7.0 * t2 * t2 / 360.0
        b = 1.0 / 3.0 + 2.0 * t2 / 15.0 + 2.0 * t2 * t2 / 63.0
    else:
        sin_theta = math.sin(theta)
        a = theta / sin_theta
        b = (sin_theta - theta * math.cos(theta)) / sin_theta**3
    return a * projector - b * np.outer(x - c * y, y)


@dataclass(frozen=True)
class DesiredCGALine:
    pi_hat: np.ndarray
    T_L: np.ndarray
    anchors: np.ndarray
    half_length_px: float


def make_desired_cga_line(x1, x2, focal: float = FOCAL_DEFAULT) -> DesiredCGALine:

    pi = pi_from_cga(x1, x2)
    pi_hat = pi / np.linalg.norm(pi)
    normal = PHI @ pi_hat
    rho = float(np.hypot(normal[0], normal[1]))
    if rho <= 1e-12:
        raise ValueError("期望像线退化")

    foot = -(normal[2] * focal / rho**2) * normal[:2]
    tangent_2d = np.array([-normal[1], normal[0]]) / rho
    uv1, uv2 = project(np.asarray(x1), focal), project(np.asarray(x2), focal)
    half_length = 0.5 * float(np.linalg.norm(uv2 - uv1))
    if half_length <= 1e-9:
        raise ValueError("期望线段投影长度为零")

    anchors_uv = np.vstack(
        [foot - half_length * tangent_2d, foot + half_length * tangent_2d]
    )
    anchors = np.c_[anchors_uv, np.full(2, focal)]
    return DesiredCGALine(
        pi_hat=pi_hat,
        T_L=(anchors / rho) @ PHI,
        anchors=anchors,
        half_length_px=half_length,
    )


def cga_line_camera_block(x1, x2, desired: DesiredCGALine):


    pi = pi_from_cga(x1, x2)
    aligned, sign, alignment = sign_align(pi, desired.pi_hat)
    J_unit = normalized_pi_jacobian(pi, raw_pi_jacobian_cga(x1, x2), sign)
    residual = desired.T_L @ projective_log(aligned, desired.pi_hat)
    jacobian = desired.T_L @ d_projective_log(aligned, desired.pi_hat) @ J_unit
    return residual, jacobian, alignment


@dataclass(frozen=True)
class DesiredPolarLine:
    n_unit: np.ndarray
    rho: float
    theta: float


def make_desired_polar_line(x1, x2, focal: float = FOCAL_DEFAULT) -> DesiredPolarLine:
    moment = line_moment(x1, x2)
    q = float(np.hypot(moment[0], moment[1]))
    if q <= 1e-12:
        raise ValueError("期望极坐标线退化")
    return DesiredPolarLine(
        n_unit=moment / np.linalg.norm(moment),
        rho=-focal * float(moment[2]) / q,
        theta=math.atan2(float(moment[1]), float(moment[0])),
    )


def wrap_pi(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def polar_from_normal(normal: np.ndarray, desired: DesiredPolarLine, focal=FOCAL_DEFAULT):
    q = float(np.hypot(normal[0], normal[1]))
    if q <= 1e-12:
        raise ValueError("退化极坐标线")
    sign = 1.0 if float((normal / np.linalg.norm(normal)) @ desired.n_unit) >= 0.0 else -1.0
    rho = -focal * sign * float(normal[2]) / q
    theta = math.atan2(sign * normal[1], sign * normal[0])
    return rho, theta, sign


def polar_residual_from_normal(normal, desired: DesiredPolarLine, focal=FOCAL_DEFAULT):
    rho, theta, _ = polar_from_normal(normal, desired, focal)
    return np.array([rho - desired.rho, wrap_pi(theta - desired.theta)])


def d_polar_d_normal(normal, desired: DesiredPolarLine, focal=FOCAL_DEFAULT) -> np.ndarray:
    _, _, sign = polar_from_normal(normal, desired, focal)
    n1, n2, n3 = normal
    q = float(np.hypot(n1, n2))
    grad_rho = sign * np.array(
        [focal * n3 * n1 / q**3, focal * n3 * n2 / q**3, -focal / q]
    )
    grad_theta = np.array([-n2 / q**2, n1 / q**2, 0.0])
    return np.vstack([grad_rho, grad_theta])


def polar_line_camera_block(x1, x2, desired: DesiredPolarLine, focal=FOCAL_DEFAULT):
    moment = line_moment(x1, x2)
    residual = polar_residual_from_normal(moment, desired, focal)
    J_moment = PHI @ raw_pi_jacobian(x1, x2)
    return residual, d_polar_d_normal(moment, desired, focal) @ J_moment


