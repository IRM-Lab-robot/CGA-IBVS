"""刚体变换工具；速度向量按 [v; omega] 排列。"""

from __future__ import annotations

import numpy as np


def skew(w) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    return np.array([[0.0, -w[2], w[1]],
                     [w[2], 0.0, -w[0]],
                     [-w[1], w[0], 0.0]])


def unskew(W: np.ndarray) -> np.ndarray:
    return np.array([W[2, 1], W[0, 2], W[1, 0]])


def log_se3(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    tr = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    th = float(np.arccos(tr))
    if th < 1e-10:
        w = 0.5 * unskew(R - R.T)
        Vinv = np.eye(3) - 0.5 * skew(w)
    else:
        w = (th / (2.0 * np.sin(th))) * unskew(R - R.T)
        W = skew(w)
        A = (1.0 / th**2) * (1.0 - (th * np.sin(th)) / (2.0 * (1.0 - np.cos(th))))
        Vinv = np.eye(3) - 0.5 * W + A * (W @ W)
    return np.r_[Vinv @ t, w]


