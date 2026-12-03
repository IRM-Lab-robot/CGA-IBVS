"""滑模到达律、阻尼最小二乘与相机速度限幅。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ControllerConfig:
    mu_min: float = 0.05
    mu_max: float = 0.05
    sigma0: float = 0.0
    max_v: float = 0.04
    max_w: float = 0.15

    smc_lambda: float = 0.8
    smc_k: float = 0.5
    smc_boundary: float = 0.25
    smc_derivative_alpha: float = 0.25
    smc_derivative_limit: float = 200.0


def damping(sigma_min: float, cfg: ControllerConfig) -> float:
    if cfg.sigma0 <= 0.0 or sigma_min >= cfg.sigma0:
        return cfg.mu_min
    delta = cfg.mu_max - cfg.mu_min
    return cfg.mu_min + delta * (1.0 - sigma_min / cfg.sigma0) ** 2


def damped_least_squares(J: np.ndarray, target: np.ndarray, mu: float) -> np.ndarray:
    J = np.asarray(J, dtype=float)
    target = np.asarray(target, dtype=float)
    return np.linalg.solve(J.T @ J + mu**2 * np.eye(J.shape[1]), J.T @ target)


def global_saturate_twist(xi: np.ndarray, cfg: ControllerConfig):
    xi = np.asarray(xi, dtype=float)
    linear = float(np.linalg.norm(xi[:3]))
    angular = float(np.linalg.norm(xi[3:]))
    scale = min(
        1.0,
        cfg.max_v / linear if linear > 0.0 else np.inf,
        cfg.max_w / angular if angular > 0.0 else np.inf,
    )
    return xi * scale, float(scale)


class SlidingModeController:
    """误差导数经低通滤波后构造滑模变量。"""

    def __init__(self, cfg: ControllerConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.previous_error = None
        self.filtered_error_dot = None

    @staticmethod
    def boundary_sat(value: np.ndarray, boundary: float) -> np.ndarray:
        boundary = max(float(boundary), 1e-9)
        return np.clip(value / boundary, -1.0, 1.0)

    def command(self, error: np.ndarray, J_joint: np.ndarray, dt: float, mu: float):
        error = np.asarray(error, dtype=float)
        if self.previous_error is None:
            derivative_raw = np.zeros_like(error)
        else:
            derivative_raw = (error - self.previous_error) / max(float(dt), 1e-9)
        derivative_raw = np.clip(
            derivative_raw,
            -self.cfg.smc_derivative_limit,
            self.cfg.smc_derivative_limit,
        )

        if self.filtered_error_dot is None:
            derivative = derivative_raw
        else:
            alpha = float(np.clip(self.cfg.smc_derivative_alpha, 0.0, 1.0))
            derivative = (1.0 - alpha) * self.filtered_error_dot + alpha * derivative_raw

        sliding = derivative + self.cfg.smc_lambda * error
        switching = self.boundary_sat(sliding, self.cfg.smc_boundary)
        desired_error_velocity = (
            -self.cfg.smc_lambda * error - self.cfg.smc_k * switching
        )
        qdot = damped_least_squares(J_joint, desired_error_velocity, mu)

        self.previous_error = error.copy()
        self.filtered_error_dot = derivative.copy()
        return qdot, {
            "sliding_norm": float(np.linalg.norm(sliding)),
            "error_dot_norm": float(np.linalg.norm(derivative)),
            "switching_norm": float(np.linalg.norm(switching)),
            "desired_error_velocity_norm": float(np.linalg.norm(desired_error_velocity)),
        }
