"""UR5 场景接口、状态读取与动态关节位置控制。"""

from __future__ import annotations

import math
import time

import numpy as np


import cga_ibvs_sim.core.features as F
from cga_ibvs_sim.core import se3
from cga_ibvs_sim.core.controller import (
    ControllerConfig,
    SlidingModeController,
    damping,
    global_saturate_twist,
)
from robot_backend import mat_to_pose6


def pose7_to_mat(p):
    x, y, z, qx, qy, qz, qw = p
    R = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
    ])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [x, y, z]
    return T


class CoppeliaLineIBVSRobot:

    def __init__(self, settings, logger=None, port=23080):
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient

        self.dt = float(settings["dt"])
        mu = float(settings["damping"])
        self.cfg = ControllerConfig(
            mu_min=mu, mu_max=mu, sigma0=0.0,
            max_v=float(settings["max_v"]), max_w=float(settings["max_w"]),
            smc_lambda=float(settings["smc_lambda"]),
            smc_k=float(settings["smc_k"]),
            smc_boundary=float(settings["smc_boundary"]),
            smc_derivative_alpha=float(settings["smc_derivative_alpha"]),
            smc_derivative_limit=float(settings["smc_derivative_limit"]),
        )
        self.control_law = "smc"
        self.joint_actuation = "dynamic_position"
        self.smc = SlidingModeController(self.cfg)
        self.dynamic_max_torque_nm = np.asarray(settings["dynamic_max_torque_nm"], dtype=float)
        self.max_joint_target_lead_rad = float(settings["max_joint_target_lead_rad"])
        self.max_joint_speed = float(settings["max_joint_speed"])
        if self.dynamic_max_torque_nm.shape != (6,) or np.any(self.dynamic_max_torque_nm <= 0):
            raise ValueError("dynamic_max_torque_nm 必须包含六个正数")
        if self.max_joint_target_lead_rad <= 0 or self.max_joint_speed <= 0:
            raise ValueError("关节角领先量和速度上限必须为正")
        self.enable_global_dynamics = bool(settings["enable_global_dynamics"])
        self.disable_ur5_model_scripts = bool(settings["disable_ur5_model_scripts"])
        self.auto_repair_dynamic_scene = bool(settings["auto_repair_dynamic_scene"])
        self.dynamic_preflight_probe = bool(settings["dynamic_preflight_probe"])
        self.dynamic_probe_joint_index = int(settings["dynamic_probe_joint_index"])
        self.dynamic_probe_delta_rad = float(settings["dynamic_probe_delta_rad"])
        self.dynamic_probe_steps = int(settings["dynamic_probe_steps"])
        self.dynamic_probe_min_motion_rad = float(settings["dynamic_probe_min_motion_rad"])
        if not 0 <= self.dynamic_probe_joint_index < 6:
            raise ValueError("dynamic_probe_joint_index 必须在 0–5 之间")
        if self.dynamic_probe_steps < 2 or min(self.dynamic_probe_delta_rad, self.dynamic_probe_min_motion_rad) <= 0:
            raise ValueError("关节动作检查的步数或位移参数无效")
        self.no_motion_steps = int(settings["no_motion_steps"])
        self.no_motion_command_threshold = float(settings["no_motion_command_threshold"])
        self.no_motion_position_threshold = float(settings["no_motion_position_threshold"])
        self.logger = logger
        self._closed = False
        self._dynamic_preflight_completed = False
        self._last_dynamic_report = {}
        self._line_geometry_logged = False
        self._joint_target = None
        self._last_qdot_command = np.zeros(6)
        self._last_qdot_actual = np.zeros(6)
        self._last_joint_torque = np.zeros(6)
        self._last_sliding_norm = 0.0
        self._no_motion_counter = 0

        self.client = RemoteAPIClient(host="127.0.0.1", port=int(port))
        self.sim = self.client.require("sim")
        self.simIK = self.client.require("simIK")
        self.client.setStepping(True)
        self._find_objects()
        self._ensure_stopped()
        self._setup_ik()
        self.resx = self.sim.getObjectInt32Param(self.cam, self.sim.visionintparam_resolution_x)
        self.resy = self.sim.getObjectInt32Param(self.cam, self.sim.visionintparam_resolution_y)
        angle = self.sim.getObjectFloatParam(self.cam, self.sim.visionfloatparam_perspective_angle)
        self.focal = 0.5 * self.resx / math.tan(angle / 2.0)
        self.cx, self.cy = self.resx / 2.0, self.resy / 2.0
        self.T_w_cam_des = pose7_to_mat(settings["desired_pose"])
        self._build_desired_features()


    def _find_objects(self):
        s = self.sim
        self.base = s.getObject("/UR5")
        self.cam = self._by_alias("D435i_rgb")
        self.board = self._by_alias("TargetBoard")
        self.cross_lines = [self._by_alias(f"CrossLine{i}") for i in range(1, 5)]
        joint_type = getattr(s, "sceneobject_joint", getattr(s, "object_joint_type", None))
        if joint_type is None:
            raise RuntimeError("当前 CoppeliaSim API 缺少 joint object type 常量")
        self.joints = list(s.getObjectsInTree(self.base, joint_type, 0))[:6]
        if len(self.joints) != 6:
            raise RuntimeError(f"UR5 应有 6 个关节，当前找到 {len(self.joints)} 个")
        shape_type = getattr(s, "sceneobject_shape", getattr(s, "object_shape_type", None))
        self.shapes = (
            list(s.getObjectsInTree(self.base, shape_type, 0))
            if shape_type is not None
            else []
        )

    def _by_alias(self, alias):
        s = self.sim
        try:
            return s.getObject(f"/{alias}")
        except Exception:
            pass
        for root in (self.base,):
            for h in s.getObjectsInTree(root, s.handle_all, 0):
                try:
                    if s.getObjectAlias(h, 0) == alias:
                        return h
                except Exception:
                    continue
        return None


    def _setup_ik(self):
        s, ik = self.sim, self.simIK
        self.tip = self._by_alias("CamIKTip")
        if self.tip is None:
            self.tip = s.createDummy(0.005); s.setObjectAlias(self.tip, "CamIKTip")
            s.setObjectParent(self.tip, self.cam, False)
            s.setObjectPosition(self.tip, self.cam, [0, 0, 0])
            s.setObjectOrientation(self.tip, self.cam, [0, 0, 0])
        self.target = self._by_alias("CamIKTarget")
        if self.target is None:
            self.target = s.createDummy(0.01); s.setObjectAlias(self.target, "CamIKTarget")
        self.ik_env = ik.createEnvironment()
        self.ik_group = ik.createGroup(self.ik_env)
        ik.setGroupCalculation(self.ik_env, self.ik_group,
                               ik.method_damped_least_squares, 0.2, 5)
        ik.addElementFromScene(self.ik_env, self.ik_group, self.base, self.tip,
                               self.target, ik.constraint_pose)


    def _shape_centerline_world(self, handle):
        s = self.sim
        mins = np.array([
            s.getObjectFloatParam(handle, s.objfloatparam_objbbox_min_x),
            s.getObjectFloatParam(handle, s.objfloatparam_objbbox_min_y),
            s.getObjectFloatParam(handle, s.objfloatparam_objbbox_min_z),
        ], dtype=float)
        maxs = np.array([
            s.getObjectFloatParam(handle, s.objfloatparam_objbbox_max_x),
            s.getObjectFloatParam(handle, s.objfloatparam_objbbox_max_y),
            s.getObjectFloatParam(handle, s.objfloatparam_objbbox_max_z),
        ], dtype=float)
        extents = maxs - mins
        axis = int(np.argmax(extents))
        center = 0.5 * (mins + maxs)
        p1_local = center.copy(); p2_local = center.copy()
        p1_local[axis] = mins[axis]
        p2_local[axis] = maxs[axis]
        T = pose7_to_mat(s.getObjectPose(handle, -1))
        p1 = (T @ np.r_[p1_local, 1.0])[:3]
        p2 = (T @ np.r_[p2_local, 1.0])[:3]
        return p1, p2

    def _board_line_world(self):
        if any(handle is None for handle in self.cross_lines):
            raise RuntimeError("场景中必须包含 CrossLine1–4")
        segments = [self._shape_centerline_world(handle) for handle in self.cross_lines]
        if self.logger and not self._line_geometry_logged:
            lengths = [float(np.linalg.norm(b - a)) for a, b in segments]
            self.logger.info("CrossLine1–4 长度(m): %s", np.round(lengths, 6).tolist())
            self._line_geometry_logged = True
        return segments

    def _lines_in_cam(self, T_w_cam):
        Tcw = np.linalg.inv(T_w_cam)
        out = []
        for p1, p2 in self._board_line_world():
            x1 = (Tcw @ np.r_[p1, 1.0])[:3]
            x2 = (Tcw @ np.r_[p2, 1.0])[:3]
            out.append((x1, x2))
        return out

    def _build_desired_features(self):
        segs = self._lines_in_cam(self.T_w_cam_des)
        self.desired_cga = [F.make_desired_cga_line(a, b, self.focal) for a, b in segs]
        self.desired_polar = [F.make_desired_polar_line(a, b, self.focal) for a, b in segs]
        self.n_lines = len(segs)
        self.dim = 2 * self.n_lines


    def _object_alias(self, handle):
        try:
            return str(self.sim.getObjectAlias(handle, 0))
        except Exception:
            return str(handle)

    def _get_int_property_compat(self, handle, property_name, legacy_name, default=None):
        try:
            return int(self.sim.getIntProperty(handle, property_name))
        except Exception:
            pass
        parameter = getattr(self.sim, legacy_name, None)
        if parameter is None:
            return default
        try:
            return int(self.sim.getObjectInt32Param(handle, int(parameter)))
        except Exception:
            return default

    def _enable_global_dynamics_handling(self):
        if not self.enable_global_dynamics:
            return None
        parameter = getattr(self.sim, "boolparam_dynamics_handling_enabled", None)
        if parameter is None:
            if self.logger:
                self.logger.warning("API 缺少 boolparam_dynamics_handling_enabled，无法自动打开全局动力学")
            return None
        self.sim.setBoolParam(parameter, True)
        try:
            enabled = bool(self.sim.getBoolParam(parameter))
        except Exception:
            enabled = True
        if not enabled:
            raise RuntimeError("CoppeliaSim 全局动力学仍为 OFF，无法执行动态关节位置控制")
        return enabled

    def _set_model_bool_compat(self, property_name, value, legacy_constant_name):
        try:
            self.sim.setBoolProperty(self.base, property_name, bool(value))
            return
        except Exception:
            pass

        bit = getattr(self.sim, legacy_constant_name, None)
        if bit is None:
            raise RuntimeError(
                f"无法设置 UR5 模型属性 {property_name}：新旧 API 均不可用"
            )
        flags = int(self.sim.getModelProperty(self.base))
        if value:
            flags |= int(bit)
        else:
            flags &= ~int(bit)
        self.sim.setModelProperty(self.base, flags)

    def _get_model_bool_compat(self, property_name, legacy_constant_name):
        try:
            return bool(self.sim.getBoolProperty(self.base, property_name))
        except Exception:
            pass
        bit = getattr(self.sim, legacy_constant_name, None)
        if bit is None:
            return None
        try:
            return bool(int(self.sim.getModelProperty(self.base)) & int(bit))
        except Exception:
            return None

    def _prepare_ur5_model_for_dynamics(self):


        self._set_model_bool_compat(
            "model.notDynamic", False, "modelproperty_not_dynamic"
        )
        if self.disable_ur5_model_scripts:


            self._set_model_bool_compat(
                "model.scriptsNotActive", True, "modelproperty_scripts_inactive"
            )

        not_dynamic = self._get_model_bool_compat(
            "model.notDynamic", "modelproperty_not_dynamic"
        )
        scripts_inactive = self._get_model_bool_compat(
            "model.scriptsNotActive", "modelproperty_scripts_inactive"
        )
        if not_dynamic is True:
            raise RuntimeError("UR5 模型仍被标记为 model.notDynamic，动力学链会被整体冻结")
        if self.logger:
            self.logger.info(
                "UR5 模型级动力学属性: notDynamic=%s, scriptsNotActive=%s",
                not_dynamic, scripts_inactive,
            )
        return {
            "model_not_dynamic": not_dynamic,
            "model_scripts_inactive": scripts_inactive,
        }

    def _shape_static(self, shape):


        try:
            return not bool(self.sim.getBoolProperty(shape, "dynamic"))
        except Exception:
            pass
        parameter = getattr(self.sim, "shapeintparam_static", None)
        if parameter is None:
            return None
        try:
            return bool(self.sim.getObjectInt32Param(shape, parameter))
        except Exception:
            return None

    def _set_shape_static(self, shape, value):
        try:
            self.sim.setBoolProperty(shape, "dynamic", not bool(value))
            return
        except Exception:
            pass
        parameter = getattr(self.sim, "shapeintparam_static", None)
        if parameter is None:
            raise RuntimeError("API 缺少 shape static 属性接口")
        self.sim.setObjectInt32Param(shape, parameter, 1 if value else 0)

    def _shape_respondable(self, shape):
        try:
            return bool(self.sim.getBoolProperty(shape, "respondable"))
        except Exception:
            pass
        parameter = getattr(self.sim, "shapeintparam_respondable", None)
        if parameter is None:
            return False
        try:
            return bool(self.sim.getObjectInt32Param(shape, parameter))
        except Exception:
            return False

    def _set_shape_respondable(self, shape, value):
        try:
            self.sim.setBoolProperty(shape, "respondable", bool(value))
            return
        except Exception:
            pass
        parameter = getattr(self.sim, "shapeintparam_respondable", None)
        if parameter is None:
            raise RuntimeError("API 缺少 shape respondable 属性接口")
        self.sim.setObjectInt32Param(shape, parameter, 1 if value else 0)

    def _shape_bbox_volume(self, shape):
        try:
            mins = np.array([
                self.sim.getObjectFloatParam(shape, self.sim.objfloatparam_objbbox_min_x),
                self.sim.getObjectFloatParam(shape, self.sim.objfloatparam_objbbox_min_y),
                self.sim.getObjectFloatParam(shape, self.sim.objfloatparam_objbbox_min_z),
            ])
            maxs = np.array([
                self.sim.getObjectFloatParam(shape, self.sim.objfloatparam_objbbox_max_x),
                self.sim.getObjectFloatParam(shape, self.sim.objfloatparam_objbbox_max_y),
                self.sim.getObjectFloatParam(shape, self.sim.objfloatparam_objbbox_max_z),
            ])
            return float(np.prod(np.maximum(maxs - mins, 1e-9)))
        except Exception:
            return 0.0

    def _nearest_joint_index(self, handle):
        joint_to_index = {int(joint): index for index, joint in enumerate(self.joints)}
        current = int(handle)
        visited = set()
        while current not in (-1, int(self.base)) and current not in visited:
            visited.add(current)
            if current in joint_to_index:
                return joint_to_index[current]
            try:
                current = int(self.sim.getObjectParent(current))
            except Exception:
                break
        return None

    def _dynamic_shape_report(self):
        base_shapes = []
        link_shapes = {index: [] for index in range(6)}
        for shape in self.shapes:
            item = {
                "handle": int(shape),
                "alias": self._object_alias(shape),
                "static": self._shape_static(shape),
                "respondable": self._shape_respondable(shape),
            }
            index = self._nearest_joint_index(shape)
            if index is None:
                base_shapes.append(item)
            else:
                link_shapes[index].append(item)
        return {"base_shapes": base_shapes, "link_shapes": link_shapes}

    def _fix_base_shapes_static(self):
        fixed = []
        for shape in self.shapes:
            if self._nearest_joint_index(shape) is None:
                self._set_shape_static(shape, True)
                fixed.append(self._object_alias(shape))
        if self.logger and fixed:
            self.logger.debug("已固定第一关节之前的 UR5 base shapes: %s", fixed)
        return fixed

    def _prepare_dynamic_shape_chain(self):
        groups = {None: []}
        groups.update({index: [] for index in range(6)})
        for shape in self.shapes:
            groups[self._nearest_joint_index(shape)].append(shape)

        for shape in groups[None]:
            self._set_shape_static(shape, True)

        selected = {}
        for index in range(6):
            shapes = groups[index]
            if not shapes:
                raise RuntimeError(f"关节 J{index + 1} 后未找到任何 link shape，动力学链无效")
            respondable = [shape for shape in shapes if self._shape_respondable(shape)]
            already_dynamic = [
                shape for shape in respondable if self._shape_static(shape) is False
            ]
            candidates = already_dynamic or respondable or shapes
            chosen = max(candidates, key=self._shape_bbox_volume)
            if not respondable:
                self._set_shape_respondable(chosen, True)
            for shape in shapes:

                self._set_shape_static(shape, shape != chosen)
            try:
                mass = float(self.sim.getShapeMass(chosen))
                if not np.isfinite(mass) or mass <= 1e-6:
                    self.sim.setShapeMass(chosen, 1.0)
            except Exception:
                pass
            selected[index] = {
                "handle": int(chosen),
                "alias": self._object_alias(chosen),
            }

        for handle in list(self.shapes) + list(self.joints):
            try:
                self.sim.resetDynamicObject(handle)
            except Exception:
                pass
        if self.logger:
            self.logger.warning(
                "已自动修复 UR5 动力学链：底座固定，J1~J6 每段选用的动力学形状=%s",
                [selected[i]["alias"] for i in range(6)],
            )
        return selected

    def _joint_dynamic_report(self):
        report = []
        for index, joint in enumerate(self.joints):
            try:
                target_position = float(self.sim.getJointTargetPosition(joint))
            except Exception:
                target_position = math.nan
            try:
                target_force = float(self.sim.getJointTargetForce(joint))
            except Exception:
                try:
                    target_force = float(self.sim.getJointForce(joint))
                except Exception:
                    target_force = math.nan
            report.append(
                {
                    "joint": index + 1,
                    "alias": self._object_alias(joint),
                    "mode": self._get_joint_mode_compat(joint)[0],
                    "mode_options": self._get_joint_mode_compat(joint)[1],
                    "dyn_ctrl": self._get_int_property_compat(
                        joint, "dynCtrlMode", "jointintparam_dynctrlmode"
                    ),
                    "dyn_pos_mode": self._get_int_property_compat(
                        joint, "dynPosMode", "jointintparam_dynposctrltype"
                    ),
                    "position": float(self.sim.getJointPosition(joint)),
                    "target_position": target_position,
                    "target_force": target_force,
                }
            )
        try:
            parameter = getattr(self.sim, "boolparam_dynamics_handling_enabled")
            dynamics_enabled = bool(self.sim.getBoolParam(parameter))
        except Exception:
            dynamics_enabled = None
        return {
            "global_dynamics_enabled": dynamics_enabled,
            "model_not_dynamic": self._get_model_bool_compat(
                "model.notDynamic", "modelproperty_not_dynamic"
            ),
            "model_scripts_inactive": self._get_model_bool_compat(
                "model.scriptsNotActive", "modelproperty_scripts_inactive"
            ),
            "joints": report,
            "shapes": self._dynamic_shape_report(),
        }

    def _reset_dynamic_tree(self):
        for handle in list(self.shapes) + list(self.joints):
            try:
                self.sim.resetDynamicObject(handle)
            except Exception:
                pass

    def _probe_dynamic_position_actuation(self):
        q0 = self._get_joints()
        index = self.dynamic_probe_joint_index
        best_movement = 0.0
        best_torque = 0.0
        for direction in (1.0, -1.0):
            target = q0.copy()
            target[index] += direction * self.dynamic_probe_delta_rad
            self._set_joint_targets(target)
            for _ in range(self.dynamic_probe_steps):
                self.client.step()
            q1 = self._get_joints()
            movement = abs(float(self._joint_delta(q1, q0)[index]))
            torque = abs(float(self._joint_torque()[index]))
            best_movement = max(best_movement, movement)
            best_torque = max(best_torque, torque)
            if movement >= self.dynamic_probe_min_motion_rad:
                break
        result = {
            "joint": index + 1,
            "requested_delta_rad": self.dynamic_probe_delta_rad,
            "measured_motion_rad": best_movement,
            "measured_torque_nm": best_torque,
            "passed": bool(best_movement >= self.dynamic_probe_min_motion_rad),
        }
        if self.logger:
            log_fn = self.logger.info if result["passed"] else self.logger.warning
            log_fn("UR5 动力学执行器探针: %s", result)
        return result


    @staticmethod
    def _looks_like_argument_count_error(exc):
        message = str(exc).lower()
        markers = (
            "requires more argument",
            "not enough argument",
            "too many argument",
            "wrong number of argument",
            "invalid number of argument",
            "argument count",
            "positional argument",
            "were given",
            "was given",
        )
        return isinstance(exc, TypeError) or any(marker in message for marker in markers)

    @staticmethod
    def _decode_joint_mode_response(value):
        if isinstance(value, (tuple, list)):
            if not value:
                raise RuntimeError("sim.getJointMode returned an empty sequence")
            mode = int(value[0])
            options = int(value[1]) if len(value) > 1 else None
            return mode, options
        return int(value), None

    def _get_joint_mode_compat(self, joint):
        try:
            return self._decode_joint_mode_response(self.sim.getJointMode(joint))
        except Exception as exc:
            raise RuntimeError(
                f"读取关节模式失败 joint={joint}: {exc}"
            ) from exc

    def _set_joint_mode_compat(self, joint, mode):
        try:
            self.sim.setJointMode(joint, mode, 0)
            return
        except Exception as exc_three:
            if not self._looks_like_argument_count_error(exc_three):
                raise RuntimeError(
                    f"设置关节模式失败 joint={joint}, mode={mode}: {exc_three}"
                ) from exc_three

        try:
            self.sim.setJointMode(joint, mode)
        except Exception as exc_two:
            raise RuntimeError(
                "当前 CoppeliaSim 的 sim.setJointMode 接口既不接受 "
                f"(joint, mode, options) 也不接受 (joint, mode)。joint={joint}, "
                f"mode={mode}; 最后错误: {exc_two}"
            ) from exc_two

    def _set_int_property_compat(self, joint, property_name, value, legacy_name):
        try:
            self.sim.setIntProperty(joint, property_name, int(value))
            return
        except Exception:
            pass
        parameter = getattr(self.sim, legacy_name, None)
        if parameter is None:
            raise RuntimeError(
                f"CoppeliaSim 无法设置 {property_name}，新旧属性接口均不可用"
            )
        self.sim.setObjectInt32Param(joint, int(parameter), int(value))

    def _set_joint_target_force_compat(self, joint, torque):
        try:
            self.sim.setJointTargetForce(joint, float(torque), False)
            return
        except Exception as exc_three:
            if not self._looks_like_argument_count_error(exc_three):
                raise RuntimeError(
                    f"设置关节最大力矩失败 joint={joint}, torque={torque}: {exc_three}"
                ) from exc_three

        try:
            self.sim.setJointTargetForce(joint, float(torque))
        except Exception as exc_two:
            raise RuntimeError(
                f"当前 CoppeliaSim 无法设置关节最大力矩 joint={joint}: {exc_two}"
            ) from exc_two

    def _ensure_stopped(self, timeout=5.0):
        state = self.sim.getSimulationState()
        if state == self.sim.simulation_stopped:
            return
        self.sim.stopSimulation()
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            state = self.sim.getSimulationState()
            if state == self.sim.simulation_stopped:
                return
            try:
                self.client.step()
            except Exception:
                time.sleep(0.02)
        raise RuntimeError("等待 CoppeliaSim 停止超时，无法安全重置动力学状态")

    def _configure_initial_joint_mode(self):
        for joint in self.joints:
            self._set_joint_mode_compat(joint, self.sim.jointmode_kinematic)

    def _configure_dynamic_position_joints(self):
        position_mode = getattr(self.sim, "jointdynctrl_position", None)
        if position_mode is None:
            raise RuntimeError("当前 CoppeliaSim API 缺少 jointdynctrl_position")

        current = self._get_joints()
        for index, joint in enumerate(self.joints):
            self._set_joint_mode_compat(joint, self.sim.jointmode_dynamic)
            self._set_int_property_compat(
                joint, "dynCtrlMode", position_mode, "jointintparam_dynctrlmode"
            )

            self._set_int_property_compat(
                joint, "dynPosMode", 0, "jointintparam_dynposctrltype"
            )
            self._set_joint_target_force_compat(
                joint, self.dynamic_max_torque_nm[index]
            )
            self.sim.setJointTargetPosition(joint, float(current[index]))
            try:
                self.sim.resetDynamicObject(joint)
            except Exception:
                pass


        for index, joint in enumerate(self.joints):
            actual_mode, actual_options = self._get_joint_mode_compat(joint)
            actual_ctrl = self._get_int_property_compat(
                joint, "dynCtrlMode", "jointintparam_dynctrlmode"
            )
            if actual_mode != int(self.sim.jointmode_dynamic):
                raise RuntimeError(
                    f"J{index + 1} 未保持 Dynamic 模式: actual={actual_mode}, "
                    f"options={actual_options}"
                )
            if actual_ctrl is not None and actual_ctrl != int(position_mode):
                raise RuntimeError(
                    f"J{index + 1} 未保持 Position control: actual={actual_ctrl}, "
                    f"expected={position_mode}"
                )
        self._joint_target = current.copy()

    def _set_joint_targets(self, target):
        target = np.asarray(target, dtype=float)
        for joint, value in zip(self.joints, target):
            self.sim.setJointTargetPosition(joint, float(value))

    def _joint_velocity(self):
        values = []
        for joint in self.joints:
            try:
                values.append(float(self.sim.getJointVelocity(joint)))
            except Exception:
                values.append(0.0)
        return np.asarray(values)

    def _joint_torque(self):
        values = []
        for joint in self.joints:
            try:
                values.append(float(self.sim.getJointForce(joint)))
            except Exception:
                values.append(0.0)
        return np.asarray(values)

    def joint_state(self):
        q = self._get_joints()
        target = q.copy() if self._joint_target is None else self._joint_target.copy()
        return {
            "q": q,
            "qdot": self._joint_velocity(),
            "q_target": target,
            "torque": self._joint_torque(),
            "qdot_command": self._last_qdot_command.copy(),
            "sliding_norm": float(self._last_sliding_norm),
        }

    def _clear_trial_state(self):
        self._no_motion_counter = 0
        self.smc.reset()

    def _apply_initial_payload(self, payload, kind):
        if kind != "joints":
            raise ValueError("初始状态应为六个关节角")
        for joint, angle in zip(self.joints, payload):
            self.sim.setJointPosition(joint, float(angle))
        if self.tip is not None and self.target is not None:
            self.sim.setObjectPose(self.target, -1, self.sim.getObjectPose(self.tip, -1))

    def _set_simulation_step(self):
        try:
            self.sim.setFloatParam(
                self.sim.floatparam_simulation_time_step, float(self.dt)
            )
        except Exception as exc:
            if self.logger:
                self.logger.warning("未能自动设置仿真步长 dt=%s: %s", self.dt, exc)

    def _configure_start_once(self, payload, kind):
        self._ensure_stopped()
        self._enable_global_dynamics_handling()
        self._prepare_ur5_model_for_dynamics()
        self._configure_initial_joint_mode()
        self._fix_base_shapes_static()
        self._apply_initial_payload(payload, kind)
        self._configure_dynamic_position_joints()
        self._reset_dynamic_tree()
        self._set_simulation_step()
        self.sim.startSimulation()
        self.client.step()

    def _run_dynamic_preflight(self, payload, kind):
        """检查关节执行器，完成后恢复初始状态。"""
        if self.joint_actuation != "dynamic_position" or not self.dynamic_preflight_probe:
            return
        if self._dynamic_preflight_completed:
            return

        probe = self._probe_dynamic_position_actuation()
        if not probe["passed"] and self.auto_repair_dynamic_scene:
            before = self._joint_dynamic_report()
            if self.logger:
                self.logger.warning(
                    "关节动作检查未通过，重新配置动力学。全局动力学=%s；各关节 mode/ctrl=%s",
                    before.get("global_dynamics_enabled"),
                    [(j["alias"], j["mode"], j["dyn_ctrl"]) for j in before["joints"]],
                )
            self._ensure_stopped()
            self._configure_initial_joint_mode()
            self._apply_initial_payload(payload, kind)
            self._prepare_dynamic_shape_chain()
            self._enable_global_dynamics_handling()
            self._prepare_ur5_model_for_dynamics()
            self._configure_dynamic_position_joints()
            self._reset_dynamic_tree()
            self._set_simulation_step()
            self.sim.startSimulation()
            self.client.step()
            probe = self._probe_dynamic_position_actuation()

        self._last_dynamic_report = self._joint_dynamic_report()
        if not probe["passed"]:
            self._ensure_stopped()
            joint_lines = [
                f"J{item['joint']} {item['alias']}: mode={item['mode']}, "
                f"ctrl={item['dyn_ctrl']}, force={item['target_force']}"
                for item in self._last_dynamic_report["joints"]
            ]
            raise RuntimeError(
                "UR5 动力学预检失败：setJointTargetPosition 已写入，但探针关节仍未运动。"
                f" global_dynamics={self._last_dynamic_report.get('global_dynamics_enabled')}; "
                f" model_not_dynamic={self._last_dynamic_report.get('model_not_dynamic')}; "
                + "; ".join(joint_lines)
                + "。该场景不是有效动力学串联链，或有 simulation script 覆盖关节目标。"
            )

        self._dynamic_preflight_completed = True

        self._ensure_stopped()
        if self.logger:
            self.logger.info("UR5 动力学预检通过，正在恢复初始关节角")

    def start(self, payload, kind="joints"):
        """恢复初始关节角并启动仿真。"""
        self._clear_trial_state()
        self._configure_start_once(payload, kind)
        self._run_dynamic_preflight(payload, kind)
        if self.sim.getSimulationState() == self.sim.simulation_stopped:
            self._configure_start_once(payload, kind)

        self._last_dynamic_report = self._joint_dynamic_report()
        self._last_qdot_command = np.zeros(6)
        self._last_qdot_actual = self._joint_velocity()
        self._last_joint_torque = self._joint_torque()
        if self.logger:
            self.logger.info(
                "执行器=%s, 控制律=%s, 四条线/8维残差, 动态最大力矩=%s N·m, "
                "全局动力学=%s, model.notDynamic=%s",
                self.joint_actuation,
                self.control_law,
                np.round(self.dynamic_max_torque_nm, 3).tolist(),
                self._last_dynamic_report.get("global_dynamics_enabled"),
                self._last_dynamic_report.get("model_not_dynamic"),
            )
            self.logger.info(
                "关节动力学回读: %s",
                [
                    {
                        "J": item["joint"],
                        "alias": item["alias"],
                        "mode": item["mode"],
                        "ctrl": item["dyn_ctrl"],
                        "force": round(item["target_force"], 3)
                        if np.isfinite(item["target_force"])
                        else item["target_force"],
                    }
                    for item in self._last_dynamic_report["joints"]
                ],
            )


    def close(self, stop_simulation=True, timeout=5.0):
        """停止仿真并释放远程连接。"""
        if self._closed:
            return
        self._closed = True

        try:
            if stop_simulation:
                state = self.sim.getSimulationState()
                if state != self.sim.simulation_stopped:
                    self.sim.stopSimulation()
                    deadline = time.monotonic() + float(timeout)
                    while time.monotonic() < deadline:
                        state = self.sim.getSimulationState()
                        if state == self.sim.simulation_stopped:
                            break

                        try:
                            self.client.step()
                        except Exception:
                            time.sleep(0.02)
                    if self.logger and state != self.sim.simulation_stopped:
                        self.logger.warning("等待 CoppeliaSim 停止超时，将继续释放连接")
        except Exception as exc:
            if self.logger:
                self.logger.warning("停止 CoppeliaSim 时出现异常: %s", exc)
        finally:

            try:
                self.client.setStepping(False)
            except Exception:
                pass

            try:
                if getattr(self, "ik_env", None) is not None:
                    self.simIK.eraseEnvironment(self.ik_env)
                    self.ik_env = None
            except Exception:
                pass


            try:
                close_fn = getattr(self.client, "close", None)
                if callable(close_fn):
                    close_fn()
            except Exception:
                pass

            if self.logger:
                self.logger.info("CoppeliaSim ZMQ 会话已平稳结束")


    def _cam_mat(self):
        return pose7_to_mat(self.sim.getObjectPose(self.cam, -1))

    def _cam_rel(self):
        return np.linalg.inv(self.T_w_cam_des) @ self._cam_mat()

    def camera_pose6(self):
        return mat_to_pose6(self._cam_rel())

    def camera_world_pose6(self):
        return mat_to_pose6(self._cam_mat())

    def desired_camera_world_pose6(self):
        return mat_to_pose6(self.T_w_cam_des).copy()

    def desired_line_pixels(self):
        segments = self._lines_in_cam(self.T_w_cam_des)
        return np.asarray(
            [[self._project_px(x1), self._project_px(x2)] for x1, x2 in segments],
            dtype=float,
        )

    def image_size_px(self):
        return int(self.resx), int(self.resy)

    def _current_lines_3d(self):
        return self._lines_in_cam(self._cam_mat())

    def residual8(self):
        segs = self._current_lines_3d()
        blocks = []
        for (x1, x2), des in zip(segs, self.desired_cga):
            n = F.line_moment(x1, x2)
            blocks.append(des.anchors @ n / np.hypot(n[0], n[1]))
        return np.concatenate(blocks)

    def rms(self):
        return float(np.linalg.norm(self.residual8()) / math.sqrt(self.dim))

    def line_pixels(self):
        segs = self._current_lines_3d()
        px = []
        for x1, x2 in segs:
            px.append([self._project_px(x1), self._project_px(x2)])
        return np.array(px)

    def _project_px(self, Xc):
        u = self.focal * Xc[0] / Xc[2] + self.cx
        v = self.focal * Xc[1] / Xc[2] + self.cy
        return [u, v]

    def visible(self):
        px = self.line_pixels().reshape(-1, 2)
        return bool(np.all(px[:, 0] >= 0) and np.all(px[:, 0] <= self.resx)
                    and np.all(px[:, 1] >= 0) and np.all(px[:, 1] <= self.resy))

    def pose_error(self):
        T = self._cam_rel()
        te_mm = float(np.linalg.norm(T[:3, 3]) * 1000.0)
        ang = float(np.degrees(np.linalg.norm(se3.log_se3(T)[3:]))) \
            if hasattr(se3, "log_se3") else float(np.degrees(
                math.acos(max(-1.0, min(1.0, (np.trace(T[:3, :3]) - 1) / 2)))))
        return te_mm, ang


    def _get_joints(self):
        return np.array([self.sim.getJointPosition(j) for j in self.joints])


    def camera_jacobian(self):
        """将关节速度映射为相机体坐标系中的 [v; omega]。"""
        s = self.sim
        Tc = pose7_to_mat(s.getObjectPose(self.cam, self.base))
        pc, Rbc = Tc[:3, 3], Tc[:3, :3]
        Jg = np.zeros((6, 6))
        for i, j in enumerate(self.joints):
            Tj = pose7_to_mat(s.getObjectPose(j, self.base))
            z, p = Tj[:3, 2], Tj[:3, 3]
            Jg[:3, i] = np.cross(z, pc - p)
            Jg[3:, i] = z
        Rblk = np.zeros((6, 6))
        Rblk[:3, :3] = Rbc.T; Rblk[3:, 3:] = Rbc.T
        return Rblk @ Jg


    @staticmethod
    def _joint_delta(q_after, q_before):
        delta = np.asarray(q_after) - np.asarray(q_before)
        return np.arctan2(np.sin(delta), np.cos(delta))

    def _feature_task(self, method, segments):
        residual_blocks, jacobian_blocks = [], []
        for index, (x1, x2) in enumerate(segments):
            if method == "proposed":
                residual, jacobian, _ = F.cga_line_camera_block(
                    x1, x2, self.desired_cga[index]
                )
            elif method == "classical":
                residual, jacobian = F.polar_line_camera_block(
                    x1, x2, self.desired_polar[index], self.focal
                )
            else:
                raise ValueError(f"未知直线表示: {method}")
            residual_blocks.append(residual)
            jacobian_blocks.append(jacobian)
        residual = np.concatenate(residual_blocks)
        jacobian = np.vstack(jacobian_blocks)
        singular = np.linalg.svd(jacobian, compute_uv=False)
        diag = {
            "rank": int(np.linalg.matrix_rank(jacobian, tol=1e-9)),
            "sigma_min": float(singular[-1]),
            "cond": float(singular[0] / max(singular[-1], 1e-15)),
        }
        return residual, jacobian, diag

    def _compute_joint_command(self, error, J_camera, J_robot, diag):

        J_joint = J_camera @ J_robot
        singular_joint = np.linalg.svd(J_joint, compute_uv=False)
        sigma_joint = float(singular_joint[-1])
        mu = damping(sigma_joint, self.cfg)

        qdot, smc_diag = self.smc.command(
            error, J_joint, self.dt, mu
        )
        diag.update(smc_diag)


        xi_raw = J_robot @ qdot
        xi_limited, scale = global_saturate_twist(xi_raw, self.cfg)
        qdot = qdot * scale
        diag.update(
            {
                "rank_joint": int(np.linalg.matrix_rank(J_joint, tol=1e-9)),
                "sigma_min_joint": sigma_joint,
                "condition_joint": float(
                    singular_joint[0] / max(singular_joint[-1], 1e-15)
                ),
                "damping": float(mu),
                "twist_scale": float(scale),
            }
        )
        return qdot, xi_limited, diag


    def step(self, method_engine):
        segments = self._current_lines_3d()
        error, J_camera, diag = self._feature_task(method_engine, segments)
        J_robot = self.camera_jacobian()
        qdot_raw, _, diag = self._compute_joint_command(
            error, J_camera, J_robot, diag
        )

        if not np.all(np.isfinite(qdot_raw)):
            raise RuntimeError(f"控制器输出非有限关节速度: {qdot_raw}")


        qdot = qdot_raw.copy()

        if self.max_joint_speed > 0.0:
            qdot = np.clip(qdot, -self.max_joint_speed, self.max_joint_speed)

        q_before = self._get_joints()
        if self._joint_target is None:
            self._joint_target = q_before.copy()
        self._joint_target = self._joint_target + qdot * self.dt

        lead = self._joint_delta(self._joint_target, q_before)
        lead = np.clip(
            lead,
            -self.max_joint_target_lead_rad,
            self.max_joint_target_lead_rad,
        )
        self._joint_target = q_before + lead
        self._set_joint_targets(self._joint_target)

        self.client.step()
        q_after = self._get_joints()
        qdot_actual = self._joint_delta(q_after, q_before) / self.dt
        torque = self._joint_torque()


        if (
            self.joint_actuation == "dynamic_position"
            and np.linalg.norm(qdot) > self.no_motion_command_threshold
            and np.linalg.norm(self._joint_delta(q_after, q_before))
            < self.no_motion_position_threshold
        ):
            self._no_motion_counter += 1
        else:
            self._no_motion_counter = 0
        if self._no_motion_counter >= self.no_motion_steps:
            report = self._joint_dynamic_report()
            compact = [
                (
                    item["joint"],
                    item["alias"],
                    item["mode"],
                    item["dyn_ctrl"],
                    item["target_force"],
                )
                for item in report["joints"]
            ]
            raise RuntimeError(
                f"{method_engine}: 控制器连续 {self.no_motion_steps} 个物理步请求运动，"
                "但 UR5 动态关节未移动。"
                f"global_dynamics={report.get('global_dynamics_enabled')}, "
                f"joint(mode,ctrl,force)={compact}。"
                "场景可能有脚本覆盖目标角，或动力学 link shape 配置失效。"
            )

        self._last_qdot_command = qdot.copy()
        self._last_qdot_actual = qdot_actual.copy()
        self._last_joint_torque = torque.copy()
        self._last_sliding_norm = float(diag.get("sliding_norm", 0.0))
        self._last_xi = J_robot @ qdot
        diag.update(
            {
                "qdot_command_norm": float(np.linalg.norm(qdot)),
                "qdot_actual_norm": float(np.linalg.norm(qdot_actual)),
                "joint_tracking_error_norm": float(
                    np.linalg.norm(self._joint_delta(self._joint_target, q_after))
                ),
                "joint_torque_norm": float(np.linalg.norm(torque)),
                "no_motion_counter": int(self._no_motion_counter),
                "control_law": self.control_law,
                "joint_actuation": self.joint_actuation,
            }
        )

        return self._last_xi, diag


