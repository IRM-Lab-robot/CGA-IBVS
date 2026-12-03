"""关节初始状态与相机位姿坐标。"""

from __future__ import annotations

import math
import numpy as np

METHOD_TO_ENGINE = {
    "CGA_PROPOSED": "proposed",
    "CLASSICAL_POLAR": "classical",
}


def mat_to_pose6(T: np.ndarray) -> np.ndarray:
    p = T[:3, 3]
    R = T[:3, :3]
    roll = math.atan2(R[2, 1], R[2, 2])
    pitch = math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2]))
    yaw = math.atan2(R[1, 0], R[0, 0])
    return np.array([p[0], p[1], p[2], roll, pitch, yaw], dtype=float)


def build_pose_set(name, values):
    if name != "joints":
        raise ValueError("初始状态应使用关节角")
    output = []
    for item in values:
        degrees = np.asarray(item, dtype=float)
        if degrees.shape != (6,) or not np.all(np.isfinite(degrees)):
            raise ValueError("每组初始状态应为六个有限角度值")
        output.append((np.deg2rad(degrees), degrees.copy(), "joints"))
    return output
