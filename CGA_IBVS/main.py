"""五组初始关节配置下的两种直线表示实验。"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import Experiment, ExperimentStatus, Method
from robot_backend import build_pose_set


def setup_logger(directory, level_name="INFO"):
    Path(directory).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("cga_ur5_line_ibvs")
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    logger.handlers.clear()
    formatter = logging.Formatter("[%(levelname)s] %(asctime)s - %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(Path(directory) / "debug.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger


def normalize_experiment_config(experiments):
    ex = dict(experiments)
    initial, target = ex["initial"], ex["target"]
    if initial["mode"] != "joints" or target["mode"] != "camera_pose":
        raise ValueError("配置应包含初始关节角和目标相机位姿")
    values = np.asarray(initial["values"], dtype=float)
    if values.ndim != 2 or values.shape[1] != 6 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("initial.values 应为非空的 N × 6 角度数组")
    pose = np.asarray(target["value"], dtype=float)
    if pose.shape != (7,) or not np.all(np.isfinite(pose)):
        raise ValueError("target.value 应包含位置和四元数，共七个数")
    if not np.isclose(np.linalg.norm(pose[3:]), 1.0):
        raise ValueError("目标四元数应为单位四元数")
    if min(ex["dt"], ex["t_max"], ex["damping"], ex["smc_lambda"], ex["smc_k"], ex["smc_boundary"]) <= 0:
        raise ValueError("时间、阻尼和控制增益必须为正")
    if not 0 <= ex["smc_derivative_alpha"] <= 1:
        raise ValueError("smc_derivative_alpha 应在 [0, 1] 内")
    ex["pose_set"] = "joints"
    ex["custom_offsets"] = initial["values"]
    ex["n_trials"] = len(values)
    ex["desired_pose"] = target["value"]
    ex["control_law"] = "smc"
    ex["joint_actuation"] = "dynamic_position"
    return ex


def build_robot(ex, backend, logger):
    if backend != "coppeliasim":
        raise ValueError("backend 应为 coppeliasim")
    from robot_backend_coppeliasim import CoppeliaLineIBVSRobot
    return CoppeliaLineIBVSRobot(
        ex, logger=logger, port=int(os.environ.get("CGA_RPC_PORT", "23080"))
    )


def build_paired_table(summary):
    proposed = summary[summary.method == "CGA_PROPOSED"].set_index("trial")
    classical = summary[summary.method == "CLASSICAL_POLAR"].set_index("trial")
    common = sorted(set(proposed.index) & set(classical.index))
    if not common:
        return None

    proposed_ok = proposed.loc[common, "status"].eq("SUCCESS").to_numpy()
    classical_ok = classical.loc[common, "status"].eq("SUCCESS").to_numpy()
    both_ok = proposed_ok & classical_ok
    rows = [
        {
            "metric": "success_rate",
            "n": len(common),
            "n_paired_success": int(np.sum(both_ok)),
            "proposed_mean": float(np.mean(proposed_ok)),
            "classical_mean": float(np.mean(classical_ok)),
            "mean_reduction_percent": float(
                100.0 * (np.mean(proposed_ok) - np.mean(classical_ok))
            ),
            "proposed_wins": int(np.sum(proposed_ok & ~classical_ok)),
        }
    ]
    keys = [
        "initial_rms_px",
        "settling_time_1px_s",
        "final_rms_px",
        "steady_state_rms_px",
        "minimum_rms_px",
        "integrated_rms_px_s",
        "camera_path_length_m",
        "joint_path_length_rad",
        "joint_command_variation",
        "mean_joint_torque_nm",
        "peak_joint_torque_nm",
        "final_joint_tracking_error_rad",
        "translation_error_mm",
        "rotation_error_deg",
    ]
    for key in keys:
        pv_all = proposed.loc[common, key].to_numpy(float)
        cv_all = classical.loc[common, key].to_numpy(float)
        valid = both_ok & np.isfinite(pv_all) & np.isfinite(cv_all)
        if not np.any(valid):
            continue
        pv = pv_all[valid]
        cv = cv_all[valid]
        rows.append(
            {
                "metric": key,
                "n": int(np.sum(valid)),
                "n_paired_success": int(np.sum(both_ok)),
                "proposed_mean": float(np.mean(pv)),
                "classical_mean": float(np.mean(cv)),
                "mean_reduction_percent": float(
                    100.0 * (np.mean(cv) - np.mean(pv))
                    / max(abs(np.mean(cv)), 1e-12)
                ),
                "proposed_wins": int(np.sum(pv < cv)),
            }
        )
    return pd.DataFrame(rows)


def _paired_success_trials(summary):
    proposed = summary[summary.method == "CGA_PROPOSED"].set_index("trial")
    classical = summary[summary.method == "CLASSICAL_POLAR"].set_index("trial")
    common = sorted(set(proposed.index) & set(classical.index))
    return [
        trial
        for trial in common
        if proposed.at[trial, "status"] == "SUCCESS"
        and classical.at[trial, "status"] == "SUCCESS"
    ]


def _build_average_table(summary, definitions, include_reduction=False):
    paired_trials = _paired_success_trials(summary)
    proposed_rows = summary[summary.method == "CGA_PROPOSED"].set_index("trial")
    classical_rows = summary[summary.method == "CLASSICAL_POLAR"].set_index("trial")
    rows = []
    for label, key, unit in definitions:
        proposed_all = proposed_rows.loc[paired_trials, key].to_numpy(float)
        classical_all = classical_rows.loc[paired_trials, key].to_numpy(float)
        valid = np.isfinite(proposed_all) & np.isfinite(classical_all)
        proposed_values = proposed_all[valid]
        classical_values = classical_all[valid]
        row = {
            "metric": label,
            "unit": unit,
            "n_paired": int(np.sum(valid)),
            "CGA_PROPOSED": (
                float(np.mean(proposed_values))
                if proposed_values.size
                else float("nan")
            ),
            "CLASSICAL_POLAR": (
                float(np.mean(classical_values))
                if classical_values.size
                else float("nan")
            ),
        }
        if include_reduction:
            proposed = row["CGA_PROPOSED"]
            classical = row["CLASSICAL_POLAR"]
            if np.isfinite(proposed) and np.isfinite(classical):
                row["CGA_REDUCTION_PERCENT"] = float(
                    100.0 * (classical - proposed) / max(abs(classical), 1e-12)
                )
            else:
                row["CGA_REDUCTION_PERCENT"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def build_average_metrics_table(summary):
    definitions = [
        ("Average Initial RMS Error", "initial_rms_px", "px"),
        ("Average Final RMS Error", "final_rms_px", "px"),
        ("Average Steady-State RMS Error", "steady_state_rms_px", "px"),
        ("Average Minimum RMS Error", "minimum_rms_px", "px"),
        ("Average Settling Time to 1 px", "settling_time_1px_s", "s"),
        ("Average Camera Path Length", "camera_path_length_m", "m"),
    ]
    return _build_average_table(summary, definitions)


def build_average_joint_metrics_table(summary):
    definitions = [
        ("Average Joint Path Length", "joint_path_length_rad", "rad"),
        (
            "Average Joint-Command Variation",
            "joint_command_variation",
            "rad/s",
        ),
        ("Average Mean Joint Torque", "mean_joint_torque_nm", "N m"),
        ("Average Peak Joint Torque", "peak_joint_torque_nm", "N m"),
        (
            "Average Final Joint Tracking Error",
            "final_joint_tracking_error_rad",
            "rad",
        ),
    ]
    return _build_average_table(summary, definitions, include_reduction=True)


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("config.json"))
    with open(config_path, "r", encoding="utf-8") as stream:
        config = json.load(stream)
    config["experiments"] = normalize_experiment_config(config["experiments"])

    output_dir = Path(os.environ.get("CGA_OUTPUT_DIR", str(Path("outputs") / time.strftime("%Y%m%d_%H%M%S"))))
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2, ensure_ascii=False)
    logger = setup_logger(output_dir, config.get("log_level", "INFO"))

    backend = config.get("backend", "coppeliasim")
    ex = config["experiments"]
    methods = [Method[name] for name in config.get(
        "methods", ["CGA_PROPOSED", "CLASSICAL_POLAR"]
    )]
    required = {"CGA_PROPOSED", "CLASSICAL_POLAR"}
    if set(method.name for method in methods) != required:
        raise ValueError("methods 应包含 CGA_PROPOSED 和 CLASSICAL_POLAR")

    logger.info("四条线，每种表示的误差维数为 8")
    logger.info(
        "控制律=%s, 执行器=%s, 参数=(lambda=%s,K=%s,phi=%s)",
        ex["control_law"],
        ex["joint_actuation"],
        ex.get("smc_lambda", 0.8),
        ex.get("smc_k", 0.5),
        ex.get("smc_boundary", 0.25),
    )

    pose_set = build_pose_set(ex["pose_set"], ex["custom_offsets"])
    robot = build_robot(ex, backend, logger)
    summary_rows = []
    steps_header = True
    try:
        total = len(pose_set) * len(methods)
        index = 0
        for trial, (payload, off6, kind) in enumerate(pose_set):
            for method in methods:
                index += 1
                logger.info(
                    "回合 %d/%d trial=%d method=%s",
                    index,
                    total,
                    trial,
                    method.name,
                )
                experiment = Experiment(
                    payload, off6, kind, method, robot, ex["dt"], ex["t_max"], logger
                )
                status, logs, metrics = experiment.run()
                n = len(logs["t"])
                data = {
                    "trial": np.full(n, trial),
                    "method": np.full(n, method.name),
                    "controller": np.full(n, ex["control_law"]),
                    "actuation": np.full(n, ex["joint_actuation"]),
                    "status": np.full(n, status.name),
                    "t": logs["t"],
                    "camera_x": logs["pose"][:, 0],
                    "camera_y": logs["pose"][:, 1],
                    "camera_z": logs["pose"][:, 2],
                    "camera_roll": logs["pose"][:, 3],
                    "camera_pitch": logs["pose"][:, 4],
                    "camera_yaw": logs["pose"][:, 5],
                    "camera_world_x": logs["world_pose"][:, 0],
                    "camera_world_y": logs["world_pose"][:, 1],
                    "camera_world_z": logs["world_pose"][:, 2],
                    "camera_world_roll": logs["world_pose"][:, 3],
                    "camera_world_pitch": logs["world_pose"][:, 4],
                    "camera_world_yaw": logs["world_pose"][:, 5],
                    "rms_px": logs["rms"],
                    "sigma_min_camera": logs["sigma_min"],
                    "sigma_min_joint": logs["sigma_min_joint"],
                    "v_norm": np.linalg.norm(logs["twist"][:, :3], axis=1),
                    "w_norm": np.linalg.norm(logs["twist"][:, 3:], axis=1),
                    "sliding_norm": logs["sliding_norm"],
                    "joint_tracking_error_rad": logs["joint_tracking_error"],
                }
                for i in range(8):
                    data[f"line_res_{i+1}"] = logs["res"][:, i]
                for line_index in range(4):
                    for endpoint_index in range(2):
                        prefix = f"line{line_index+1}_p{endpoint_index+1}"
                        data[f"{prefix}_u_px"] = logs["line_pixels"][:, line_index, endpoint_index, 0]
                        data[f"{prefix}_v_px"] = logs["line_pixels"][:, line_index, endpoint_index, 1]
                        data[f"{prefix}_desired_u_px"] = np.full(
                            n, logs["desired_line_pixels"][line_index, endpoint_index, 0]
                        )
                        data[f"{prefix}_desired_v_px"] = np.full(
                            n, logs["desired_line_pixels"][line_index, endpoint_index, 1]
                        )
                for i in range(6):
                    data[f"q{i+1}_rad"] = logs["q"][:, i]
                    data[f"qdot{i+1}_rad_s"] = logs["qdot"][:, i]
                    data[f"qdot_cmd{i+1}_rad_s"] = logs["qdot_command"][:, i]
                    data[f"q_target{i+1}_rad"] = logs["q_target"][:, i]
                    data[f"tau{i+1}_nm"] = logs["torque"][:, i]
                pd.DataFrame(data).to_csv(
                    output_dir / "steps.csv",
                    mode="a",
                    index=False,
                    header=steps_header,
                )
                steps_header = False
                summary_rows.append(
                    {
                        "trial": trial,
                        "method": method.name,
                        "controller": ex["control_law"],
                        "actuation": ex["joint_actuation"],
                        "status": status.name,
                        **metrics,
                    }
                )

        summary = pd.DataFrame(summary_rows)
        summary.to_csv(output_dir / "summary.csv", index=False)
        average_metrics = build_average_metrics_table(summary)
        average_metrics.to_csv(output_dir / "average_metrics.csv", index=False)
        logger.info("平均指标：\n%s", average_metrics.to_string(index=False))
        average_joint_metrics = build_average_joint_metrics_table(summary)
        average_joint_metrics.to_csv(
            output_dir / "average_joint_metrics.csv", index=False
        )
        logger.info(
            "平均关节指标：\n%s", average_joint_metrics.to_string(index=False)
        )
        paired = build_paired_table(summary)
        if paired is not None:
            paired.to_csv(output_dir / "paired.csv", index=False)
            logger.info("配对结果：\n%s", paired.to_string(index=False))

        logger.info("结果目录：%s", output_dir)
    finally:
        robot.close(
            stop_simulation=ex.get("stop_simulation_on_exit", True),
            timeout=ex.get("stop_timeout_s", 5.0),
        )


if __name__ == "__main__":
    main()
