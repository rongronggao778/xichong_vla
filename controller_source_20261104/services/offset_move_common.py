import agibot_gdk
import time
import math

# ─────────────────────────────────────────────
# 坐标系说明（末端）：
#   X+  向前   Y+  向左   Z+  向上
# ─────────────────────────────────────────────

LEFT_NAME  = "arm_l_end_link"
RIGHT_NAME = "arm_r_end_link"

# ── 控制参数 ──────────────────────────────────
MAX_STEP_CM = 0.1       # 单步最大位移（厘米）
MAX_ANGLE_STEP_DEG = 0.10  # 轨迹相邻点最大旋转角（度）
LIFETIME = 0.10         # 指令生命周期（秒），覆盖 50 Hz 发送抖动
RATE_HZ = 50.0          # 发送频率（Hz）
# 小于约 2 cm 的纠偏若只按 1 mm/步规划，持续时间可能短于控制器稳定
# 跟随所需时间。至少发送 0.4 s 轨迹，不改变目标和到位误差阈值。
MIN_TRAJECTORY_STEPS = 20
# 实机验证显示末端在0.1s级已到位；保留0.4s目标保持和3次反馈，兼顾节拍与
# 左臂保持/右臂到位校验。不要再低于这些值，避免视觉紧接着读取仍在收敛的TF。
FINAL_HOLD_SEC = 0.40
VERIFY_SAMPLES = 3
VERIFY_INTERVAL = 0.05
VERIFY_MAX_ATTEMPTS = 3  # 有限次只读复核；失败必须返回，不能阻塞服务
INACTIVE_MAX_DRIFT_M = 0.0025      # 未动作手臂最多允许 2.5 mm 漂移
INACTIVE_MAX_ROTATION_DEG = 1.0    # 未动作手臂最多允许 1 度姿态漂移
# 3 mm 级微动的实机反馈存在约 1.5 mm 的横向/终点波动。仅对不超过
# 5 mm 的平移采用 2 mm 容差；较大位移仍沿用原有严格阈值。
MICRO_TRANSLATION_MAX_M = 0.005
MICRO_TRANSLATION_TOLERANCE_M = 0.002

# ═══════════════════════════════════════════════════════════════
#  末端执行器控制器
# ═══════════════════════════════════════════════════════════════

class EndEffectorController:

    def __init__(self, robot):
        self.robot = robot

    # ── 数学与规划工具 ─────────────────────────────────────────────

    @staticmethod
    def slerp(q0, q1, t):
        """四元数球面线性插值 [x, y, z, w]"""
        dot = sum(q0[i] * q1[i] for i in range(4))
        if dot < 0.0:
            dot = -dot
            q1 = [-v for v in q1]
        dot = max(-1.0, min(1.0, dot))
        if dot > 0.9995:
            result = [q0[i] + t * (q1[i] - q0[i]) for i in range(4)]
            norm = math.sqrt(sum(v * v for v in result))
            return [v / norm for v in result] if norm > 0 else result
        theta_0 = math.acos(dot)
        sin_t0  = math.sin(theta_0)
        theta   = theta_0 * t
        s0 = math.cos(theta) - dot * math.sin(theta) / sin_t0
        s1 = math.sin(theta) / sin_t0
        return [s0 * q0[i] + s1 * q1[i] for i in range(4)]

    @staticmethod
    def distance(p1, p2):
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

    @staticmethod
    def rotation_distance_deg(q0, q1):
        """返回两个单位四元数的最小夹角（度）。"""
        dot = abs(sum(a * b for a, b in zip(q0, q1)))
        dot = max(-1.0, min(1.0, dot))
        return math.degrees(2.0 * math.acos(dot))

    @staticmethod
    def _quat_multiply(q1, q2):
        """Hamilton 积，输入输出均为 GDK 使用的 [x,y,z,w]。"""
        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q2
        out = [
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
        ]
        norm = math.sqrt(sum(v*v for v in out))
        if norm <= 1e-12:
            raise ValueError("旋转计算得到零四元数")
        return [v / norm for v in out]

    @classmethod
    def _apply_base_rotvec_deg(cls, orientation, rotvec_deg):
        """把 base 固定轴旋转向量左乘到当前末端方向。

        视觉侧给出的定义为 R_goal = R_delta(base) @ R_current，因此对应
        四元数必须使用 q_goal = q_delta * q_current，顺序不可交换。
        """
        angle_deg = math.sqrt(sum(float(v) ** 2 for v in rotvec_deg))
        if angle_deg <= 1e-12:
            return list(orientation)
        axis = [float(v) / angle_deg for v in rotvec_deg]
        half = math.radians(angle_deg) / 2.0
        delta = [axis[0] * math.sin(half), axis[1] * math.sin(half),
                 axis[2] * math.sin(half), math.cos(half)]
        return cls._quat_multiply(delta, orientation)

    def _n_steps(self, start_pose, goal_pose):
        dist_cm = self.distance(start_pose["position"], goal_pose["position"]) * 100.0
        angle_deg = self.rotation_distance_deg(
            start_pose["orientation"], goal_pose["orientation"])
        # 至少包含起点和终点。旧实现在 <=1 mm 时只生成起点，
        # 会把小步运动误判为“完成”。
        translation_steps = int(math.ceil(dist_cm / MAX_STEP_CM)) + 1
        rotation_steps = int(math.ceil(angle_deg / MAX_ANGLE_STEP_DEG)) + 1
        return max(translation_steps, rotation_steps, MIN_TRAJECTORY_STEPS)

    def _plan(self, start_pose, goal_pose, n_steps):
        """生成直线运动的轨迹点序列"""
        traj = []
        for i in range(n_steps):
            t = float(i) / (n_steps - 1) if n_steps > 1 else 0.0
            pos = [start_pose["position"][j] + t * (goal_pose["position"][j] - start_pose["position"][j])
                   for j in range(3)]
            quat = self.slerp(start_pose["orientation"], goal_pose["orientation"], t)
            traj.append({"position": pos, "orientation": quat})
        return traj

    def _find_pose(self, status, name):
        """从状态数据中寻找指定 link 的当前位姿"""
        for i, frame_name in enumerate(status.frame_names):
            if frame_name == name:
                p = status.frame_poses[i]
                return {
                    "position":    [p.position.x, p.position.y, p.position.z],
                    "orientation": [p.orientation.x, p.orientation.y,
                                    p.orientation.z, p.orientation.w],
                }
        raise RuntimeError(f"帧名 '{name}' 未找到")

    # ── 运动执行 ─────────────────────────────────────────────

    @staticmethod
    def _is_active(offset):
        return any(abs(v) > 1e-9 for v in offset)

    @staticmethod
    def _set_pose(target, pose):
        """把字典位姿写入 GDK 末端位姿消息。"""
        target.position.x, target.position.y, target.position.z = pose["position"]
        (target.orientation.x, target.orientation.y,
         target.orientation.z, target.orientation.w) = pose["orientation"]

    @classmethod
    def _make_both_arms_command(cls, pose_left, pose_right):
        """构造一条双臂原子指令，避免两个单臂命令在控制器内相互覆盖。"""
        command = agibot_gdk.EndEffectorPose()
        command.life_time = LIFETIME
        command.group = agibot_gdk.EndEffectorControlGroup.kBothArms
        cls._set_pose(command.left_end_effector_pose, pose_left)
        cls._set_pose(command.right_end_effector_pose, pose_right)
        return command

    def _send_both_arms_pose(self, pose_left, pose_right):
        ret = self.robot.end_effector_pose_control(
            self._make_both_arms_command(pose_left, pose_right))
        if ret != 0:
            raise RuntimeError(f"双臂末端指令返回非零: {ret}")

    def _send_trajectory(self, traj_left, traj_right):
        """每周期发送双臂目标；未动作手臂持续保持起始位姿。"""
        dt = 1.0 / RATE_HZ
        steps = max(len(traj_left), len(traj_right))
        for i in range(steps):
            started = time.monotonic()
            try:
                self._send_both_arms_pose(traj_left[i], traj_right[i])
            except Exception as exc:
                print(f"  [错误] 第 {i} 步发送异常: {exc}")
                return False
            time.sleep(max(0.0, dt - (time.monotonic() - started)))
        return True

    def _hold_targets(self, target_l, target_r):
        """在终点持续发送双臂目标，避免未动作手臂失去保持。"""
        cycles = max(1, int(FINAL_HOLD_SEC * RATE_HZ))
        for _ in range(cycles):
            started = time.monotonic()
            self._send_both_arms_pose(target_l, target_r)
            time.sleep(max(0.0, 1.0 / RATE_HZ - (time.monotonic() - started)))

    def _read_final_poses(self):
        """连续采样，返回最后一帧双臂位姿。"""
        final_l = final_r = None
        for _ in range(VERIFY_SAMPLES):
            status = self.robot.get_motion_control_status()
            if status.mode != 1 or status.error_code != 0:
                raise RuntimeError(
                    f"到位校验期间运控异常: mode={status.mode}, "
                    f"control_mode={status.control_mode}, error_code={status.error_code}")
            final_l = self._find_pose(status, LEFT_NAME)
            final_r = self._find_pose(status, RIGHT_NAME)
            time.sleep(VERIFY_INTERVAL)
        return final_l, final_r

    def _verify_arm(self, side, start, target, final,
                    requested_offset, requested_rotation_deg):
        """检查实际平移、旋转方向与终点误差。"""
        actual = [final["position"][i] - start["position"][i] for i in range(3)]
        command_len = self.distance((0.0, 0.0, 0.0), requested_offset)
        actual_len = self.distance((0.0, 0.0, 0.0), actual)
        target_error = self.distance(final["position"], target["position"])
        requested_rotation = math.sqrt(sum(float(v) ** 2 for v in requested_rotation_deg))
        actual_rotation = self.rotation_distance_deg(
            start["orientation"], final["orientation"])
        rotation_error = self.rotation_distance_deg(
            final["orientation"], target["orientation"])

        if command_len > 1e-9:
            unit = [v / command_len for v in requested_offset]
            progress = sum(actual[i] * unit[i] for i in range(3))
            lateral = math.sqrt(max(0.0, actual_len ** 2 - progress ** 2))
        else:
            progress = 0.0
            lateral = actual_len

        print(f"  [反馈] {side} 起点 XYZ(m): {[round(v, 6) for v in start['position']]}")
        print(f"  [反馈] {side} 目标 XYZ(m): {[round(v, 6) for v in target['position']]}")
        print(f"  [反馈] {side} 结果 XYZ(m): {[round(v, 6) for v in final['position']]}")
        print(f"  [反馈] {side} 实际位移(mm): {[round(v * 1000.0, 3) for v in actual]}")
        print(f"  [反馈] {side} 沿目标方向={progress * 1000.0:.3f} mm, "
              f"横向漂移={lateral * 1000.0:.3f} mm, "
              f"终点误差={target_error * 1000.0:.3f} mm")
        print(f"  [反馈] {side} 请求旋转={requested_rotation:.3f} deg, "
              f"实际旋转={actual_rotation:.3f} deg, "
              f"姿态终点误差={rotation_error:.3f} deg")

        if command_len > 1e-9:
            min_progress = max(0.0005, command_len * 0.50)
            base_tolerance = (
                MICRO_TRANSLATION_TOLERANCE_M
                if command_len <= MICRO_TRANSLATION_MAX_M
                else 0.0015
            )
            max_lateral = max(base_tolerance, command_len * 0.50)
            max_target_error = max(base_tolerance, command_len * 0.50)
            translation_ok = (progress >= min_progress and
                              lateral <= max_lateral and
                              target_error <= max_target_error)
        else:
            # 纯旋转指令必须基本保持末端位置。
            translation_ok = target_error <= 0.0015

        if requested_rotation > 1e-9:
            min_rotation = max(0.10, requested_rotation * 0.50)
            max_rotation_error = max(0.30, requested_rotation * 0.50)
            rotation_ok = (actual_rotation >= min_rotation and
                           rotation_error <= max_rotation_error)
        else:
            rotation_ok = rotation_error <= INACTIVE_MAX_ROTATION_DEG

        ok = translation_ok and rotation_ok
        if not ok:
            print(f"  [失败] {side} 末端未按位置/姿态目标到位")
        return ok

    def _verify_inactive_arm(self, side, start, final):
        """确认未动作手臂在整段 OFFSET 中保持原位。"""
        drift = self.distance(start["position"], final["position"])
        rotation = self.rotation_distance_deg(
            start["orientation"], final["orientation"])
        print(f"  [保持反馈] {side} 平移漂移={drift * 1000.0:.3f} mm, "
              f"姿态漂移={rotation:.3f} deg")
        ok = (drift <= INACTIVE_MAX_DRIFT_M and
              rotation <= INACTIVE_MAX_ROTATION_DEG)
        if not ok:
            print(f"  [失败] {side} 为未动作手臂，但保持漂移超限")
        return ok

    # ── 主流程 ───────────────────────────────────────────────

    def adjust_arms_relative(self, offset_l=(0.0, 0.0, 0.0),
                             offset_r=(0.0, 0.0, 0.0),
                             rotation_l_deg=(0.0, 0.0, 0.0),
                             rotation_r_deg=(0.0, 0.0, 0.0)) -> bool:
        """
        分别设定左右臂的相对位移 (dx, dy, dz)，单位：米。
        rotation_*_deg 是 base 固定坐标系旋转向量（度）。如果不动某只手，
        平移和旋转均传入 (0.0, 0.0, 0.0)。
        """
        print("=" * 55)
        print(f"准备执行调整：")
        print(f"  左臂偏移 (X, Y, Z): {offset_l}")
        print(f"  右臂偏移 (X, Y, Z): {offset_r}")
        print(f"  左臂旋转向量 (base/deg): {rotation_l_deg}")
        print(f"  右臂旋转向量 (base/deg): {rotation_r_deg}")
        
        active_left = self._is_active(offset_l) or self._is_active(rotation_l_deg)
        active_right = self._is_active(offset_r) or self._is_active(rotation_r_deg)
        if not active_left and not active_right:
            print("  两臂偏移均为 0，无需移动。")
            return True

        initial_status = self.robot.get_motion_control_status()
        print(f"  [运控状态] mode={initial_status.mode}, "
              f"control_mode={initial_status.control_mode}, "
              f"error_code={initial_status.error_code}")
        if initial_status.mode != 1 or initial_status.error_code != 0:
            print("  [拒绝] 机器人未处于正常使能且无错误状态")
            return False
        if initial_status.control_mode == 2:
            print("  [拒绝] 当前已处于全局笛卡尔模式2；禁止在未知保持状态下执行")
            return False

        try:
            # 禁止在本函数内切换全局控制模式。正常机直接同步发送
            # 双臂末端目标；77 号事故来自强制切换模式2后只发送右臂。
            start_l = self._find_pose(initial_status, LEFT_NAME)
            start_r = self._find_pose(initial_status, RIGHT_NAME)

            # 2. 计算目标位姿
            target_l = {
                "position": [
                    start_l["position"][0] + offset_l[0],
                    start_l["position"][1] + offset_l[1],
                    start_l["position"][2] + offset_l[2]
                ],
                "orientation": self._apply_base_rotvec_deg(
                    start_l["orientation"], rotation_l_deg)
            }

            target_r = {
                "position": [
                    start_r["position"][0] + offset_r[0],
                    start_r["position"][1] + offset_r[1],
                    start_r["position"][2] + offset_r[2]
                ],
                "orientation": self._apply_base_rotvec_deg(
                    start_r["orientation"], rotation_r_deg)
            }

            # 3. 规划轨迹
            n_l = self._n_steps(start_l, target_l)
            n_r = self._n_steps(start_r, target_r)
            n_steps = max(n_l, n_r)

            print(f"  规划步数: {n_steps} 步")

            traj_l = self._plan(start_l, target_l, n_steps)
            traj_r = self._plan(start_r, target_r, n_steps)

            # 4. 执行轨迹
            print("  正在执行双臂同步轨迹（未动作手臂保持原位）...")
            success = self._send_trajectory(traj_l, traj_r)

            if success:
                self._hold_targets(target_l, target_r)
                for verify_attempt in range(1, VERIFY_MAX_ATTEMPTS + 1):
                    print(f"  [到位复核] {verify_attempt}/{VERIFY_MAX_ATTEMPTS}")
                    time.sleep(VERIFY_INTERVAL)
                    final_l, final_r = self._read_final_poses()
                    checks = []
                    if active_left:
                        checks.append(self._verify_arm(
                            "left", start_l, target_l, final_l,
                            offset_l, rotation_l_deg))
                    else:
                        checks.append(self._verify_inactive_arm(
                            "left", start_l, final_l))
                    if active_right:
                        checks.append(self._verify_arm(
                            "right", start_r, target_r, final_r,
                            offset_r, rotation_r_deg))
                    else:
                        checks.append(self._verify_inactive_arm(
                            "right", start_r, final_r))
                    success = all(checks)
                    if success:
                        return True
                print("  [失败] 有限次到位复核结束；不重发运动，不放宽误差，返回失败")
            return False

        except Exception as exc:
            print(f"  [OFFSET异常] {type(exc).__name__}: {exc}")
            return False


# ═══════════════════════════════════════════════════════════════
#  统一入口：初始化 GDK → 执行偏移 → 释放 GDK
# ═══════════════════════════════════════════════════════════════

def run_offset(offset_l=(0.0, 0.0, 0.0), offset_r=(0.0, 0.0, 0.0)):
    """
    初始化 GDK，按给定偏移量执行双臂相对移动，最后释放 GDK。
    offset 参数格式为 (X偏移, Y偏移, Z偏移)，单位为 米。
    坐标系规则： X+(向前)， Y+(向左)， Z+(向上)
    """
    if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
        print("GDK 初始化失败")
        return
    print("GDK 初始化成功")

    robot = agibot_gdk.Robot()
    time.sleep(2)   # 等待机器人就绪

    try:
        controller = EndEffectorController(robot)
        controller.adjust_arms_relative(offset_l=offset_l, offset_r=offset_r)
    except Exception as e:
        print(f"[运行错误] {e}")

    # 释放GDK系统资源
    if agibot_gdk.gdk_release() != agibot_gdk.GDKRes.kSuccess:
        print("GDK释放失败")
    else:
        print("GDK释放成功")
