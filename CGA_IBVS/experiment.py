"""单次实验的状态记录与指标计算。"""

from __future__ import annotations

import logging
from enum import Enum

import numpy as np

from robot_backend import METHOD_TO_ENGINE


class Method(Enum):
    CGA_PROPOSED = 1
    CLASSICAL_POLAR = 2


class ExperimentStatus(Enum):
    SUCCESS = 0
    FAIL = 1


class Experiment:
    def __init__(self, initial_payload, offset6, kind, method, robot, dt, t_max, logger=None):
        self.initial_payload = initial_payload
        self.offset6 = np.asarray(offset6, dtype=float)
        self.kind = kind
        self.method = method
        self.robot = robot
        self.dt = float(dt)
        self.t_max = float(t_max)
        self.logger = logger or logging.getLogger(__name__)

    def run(self):
        status = ExperimentStatus.SUCCESS
        engine_method = METHOD_TO_ENGINE[self.method.name]
        self.robot.start(self.initial_payload, self.kind)

        steps = int(round(self.t_max / self.dt))
        t_log = np.arange(steps + 1, dtype=float) * self.dt
        pose_log = np.zeros((steps + 1, 6))
        world_pose_log = np.zeros((steps + 1, 6))
        line_pixels_log = np.zeros((steps + 1, 4, 2, 2))
        desired_world_pose = self.robot.desired_camera_world_pose6()
        desired_line_pixels = self.robot.desired_line_pixels()
        residual_log = np.zeros((steps + 1, 8))
        rms_log = np.zeros(steps + 1)
        sigma_log = np.zeros(steps + 1)
        sigma_joint_log = np.zeros(steps + 1)
        twist_log = np.zeros((steps + 1, 6))
        q_log = np.zeros((steps + 1, 6))
        qdot_log = np.zeros((steps + 1, 6))
        qdot_command_log = np.zeros((steps + 1, 6))
        q_target_log = np.zeros((steps + 1, 6))
        torque_log = np.zeros((steps + 1, 6))
        sliding_log = np.zeros(steps + 1)
        joint_tracking_error_log = np.zeros(steps + 1)
        visible = True
        used = steps + 1

        for k in range(steps + 1):
            pose_log[k] = self.robot.camera_pose6()
            world_pose_log[k] = self.robot.camera_world_pose6()
            line_pixels_log[k] = self.robot.line_pixels()
            residual_log[k] = self.robot.residual8()
            rms_log[k] = self.robot.rms()
            state = self.robot.joint_state()
            q_log[k] = state["q"]
            qdot_log[k] = state["qdot"]
            qdot_command_log[k] = state["qdot_command"]
            q_target_log[k] = state["q_target"]
            torque_log[k] = state["torque"]
            sliding_log[k] = state["sliding_norm"]

            if not self.robot.visible():
                visible = False
            if k == steps:
                break

            try:
                twist, diag = self.robot.step(engine_method)
            except Exception as exc:
                self.logger.error("控制步失败: %s", exc)
                status = ExperimentStatus.FAIL
                used = k + 1
                break

            twist_log[k] = twist
            sigma_log[k] = float(diag.get("sigma_min", 0.0))
            sigma_joint_log[k] = float(diag.get("sigma_min_joint", 0.0))
            sliding_log[k] = float(diag.get("sliding_norm", 0.0))
            joint_tracking_error_log[k] = float(
                diag.get("joint_tracking_error_norm", 0.0)
            )
            if not np.all(np.isfinite(twist)):
                status = ExperimentStatus.FAIL
                used = k + 1
                break


        t_log = t_log[:used]
        pose_log = pose_log[:used]
        world_pose_log = world_pose_log[:used]
        line_pixels_log = line_pixels_log[:used]
        residual_log = residual_log[:used]
        rms_log = rms_log[:used]
        sigma_log = sigma_log[:used]
        sigma_joint_log = sigma_joint_log[:used]
        twist_log = twist_log[:used]
        q_log = q_log[:used]
        qdot_log = qdot_log[:used]
        qdot_command_log = qdot_command_log[:used]
        q_target_log = q_target_log[:used]
        torque_log = torque_log[:used]
        sliding_log = sliding_log[:used]
        joint_tracking_error_log = joint_tracking_error_log[:used]

        translation_error_mm, rotation_error_deg = self.robot.pose_error()
        metrics = self._metrics(
            t_log,
            pose_log,
            rms_log,
            q_log,
            qdot_log,
            qdot_command_log,
            torque_log,
            joint_tracking_error_log,
            translation_error_mm,
            rotation_error_deg,
            visible,
        )
        if not visible or rms_log[-1] >= 1.0:
            status = ExperimentStatus.FAIL

        logs = {
            "t": t_log,
            "pose": pose_log,
            "world_pose": world_pose_log,
            "desired_world_pose": desired_world_pose,
            "line_pixels": line_pixels_log,
            "desired_line_pixels": desired_line_pixels,
            "res": residual_log,
            "rms": rms_log,
            "sigma_min": sigma_log,
            "sigma_min_joint": sigma_joint_log,
            "twist": twist_log,
            "q": q_log,
            "qdot": qdot_log,
            "qdot_command": qdot_command_log,
            "q_target": q_target_log,
            "torque": torque_log,
            "sliding_norm": sliding_log,
            "joint_tracking_error": joint_tracking_error_log,
        }
        self.logger.info(
            "[%s] final_rms=%.4f px, t1px=%s, joint_path=%.4f rad, status=%s",
            self.method.name,
            metrics["final_rms_px"],
            metrics["settling_time_1px_s"],
            metrics["joint_path_length_rad"],
            status.name,
        )
        return status, logs, metrics

    @staticmethod
    def _metrics(
        t,
        pose6,
        rms,
        q,
        qdot,
        qdot_command,
        torque,
        joint_tracking_error,
        translation_error_mm,
        rotation_error_deg,
        visible,
    ):
        centres = pose6[:, :3]
        tail_max = np.maximum.accumulate(rms[::-1])[::-1]
        below = np.flatnonzero(tail_max < 1.0)
        settling = float(t[below[0]]) if below.size else float("inf")
        joint_path = float(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
        camera_path = float(np.sum(np.linalg.norm(np.diff(centres, axis=0), axis=1)))
        command_variation = (
            float(np.sum(np.linalg.norm(np.diff(qdot_command, axis=0), axis=1)))
            if len(qdot_command) > 1
            else 0.0
        )
        steady_count = max(1, int(np.ceil(0.10 * len(rms))))
        return {
            "initial_rms_px": float(rms[0]),
            "final_rms_px": float(rms[-1]),
            "steady_state_rms_px": float(np.mean(rms[-steady_count:])),
            "minimum_rms_px": float(np.min(rms)),
            "settling_time_1px_s": settling,
            "integrated_rms_px_s": float(np.trapz(rms, t)),
            "camera_path_length_m": camera_path,
            "joint_path_length_rad": joint_path,
            "joint_command_variation": command_variation,
            "mean_joint_speed_rad_s": float(np.mean(np.linalg.norm(qdot, axis=1))),
            "peak_joint_speed_rad_s": float(np.max(np.linalg.norm(qdot, axis=1))),
            "mean_joint_torque_nm": float(np.mean(np.linalg.norm(torque, axis=1))),
            "peak_joint_torque_nm": float(np.max(np.linalg.norm(torque, axis=1))),
            "final_joint_tracking_error_rad": float(joint_tracking_error[-1]),
            "translation_error_mm": float(translation_error_mm),
            "rotation_error_deg": float(rotation_error_deg),
            "all_features_visible": bool(visible),
        }
