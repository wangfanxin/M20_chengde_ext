#!/usr/bin/env python3
"""M20 Pro GOS Aiming Bridge (UDP :9110 <-> ROS 2 FastDDS /STEER & /NAV_CMD).

Runs inside the persistent `scan_planner_m20pro` Docker container on GOS (10.21.31.104)
with `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`.

Receives high-rate JSON commands from Jetson Orin (10.21.31.50) over the wired gigabit
switch and safely drives M20 Pro's body Yaw & Pitch:
  - Channel "steer_dual" (default): publishes normalized yaw [-1,1] & pitch [-1,1]
    directly to /STEER (drdds/msg/Steer, RELIABLE, 20 Hz).
  - Channel "nav_plus_steer": publishes yaw_vel (rad/s) to /NAV_CMD (drdds/msg/NavCmd)
    and pitch [-1,1] to /STEER (drdds/msg/Steer).

Safety Guarantees:
  1. When IDLE, publishes NOTHING to /STEER or /NAV_CMD (zero interference with manual
     joystick, SLAM mapping, or Mode 3 autonomous navigation).
  2. Watchdog timeout (0.45 s): if Orin heartbeat stops, immediately zeroes yaw, gently
     ramps pitch back to 0.0, sends final zero frames, then stops publishing.
  3. Hard E-stop (/HES_STATUS) and RL-state (motion_state == 17) gate before any motion.
  4. Strict amplitude clamp & slew-rate limit on both yaw and pitch.
"""
import argparse
import json
import math
import socket
import threading
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, String

from drdds.msg import Gait, MotionInfo, MotionState, NavCmd, StdMsgInt32, Steer

STATE_RL_CONTROL = 17


def quat_to_rpy_deg(x: float, y: float, z: float, w: float):
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


class M20AimBridgeNode(Node):
    def __init__(self, udp_port: int = 9110):
        super().__init__("m20_fire_aim_bridge")
        self.udp_port = int(udp_port)
        self._lock = threading.Lock()

        # Telemetry state from AOS & GOS localization
        self.motion_state = None
        self.gait = None
        self.height = None
        self.hes_active = False
        self.last_info_mono = 0.0
        self.imu_rpy_deg = [0.0, 0.0, 0.0]
        self.last_imu_mono = 0.0
        self.odom_pose_world = None      # (x, y, z, yaw_rad) from /lio/odom
        self.last_odom_mono = 0.0
        self.last_fire_alert = None

        # Command state from Orin
        self.active = False
        self.releasing = False
        self.release_zero_ticks = 0
        self.dryrun = False
        self.channel = "steer_dual"     # "steer_dual" | "nav_plus_steer"
        self.target_yaw = 0.0           # normalized [-1, 1] for steer, or rad/s for nav_cmd
        self.target_pitch = 0.0         # normalized [-1, 1]
        self.target_z = 0.0             # normalized [-0.92, 0.50] body height offset in 0xF001
        self.cur_yaw = 0.0
        self.cur_pitch = 0.0
        self.cur_z = 0.0
        self.last_cmd_mono = 0.0
        self.block_reason = ""
        self.frame_seq = 0
        self.last_tick_mono = time.monotonic()

        # Safety limits
        self.max_abs_yaw = 0.85
        self.max_abs_pitch = 1.00
        self.max_abs_z = 0.72
        self.max_rate_yaw = 2.20        # units/sec
        self.max_rate_pitch = 0.85      # units/sec (slow, silky-smooth pitch, zero violent nodding!)
        self.max_rate_z = 0.70          # units/sec (ultra-smooth squat, zero wheel slip/roll!)
        self.watchdog_sec = 0.45

        reliable_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        latched_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.steer_pub = self.create_publisher(Steer, "/STEER", reliable_qos)
        self.nav_pub = self.create_publisher(NavCmd, "/NAV_CMD", reliable_qos)
        self.gait_pub = self.create_publisher(Gait, "/GAIT", reliable_qos)
        self.fire_aim_pub = self.create_publisher(Bool, "/m20/fire_aim_active", latched_qos)
        self.fire_alert_pub = self.create_publisher(String, "/m20/fire_alert", latched_qos)
        self.fire_pose_pub = self.create_publisher(PoseStamped, "/m20/fire_target_pose", latched_qos)
        self.fire_standoff_pub = self.create_publisher(PoseStamped, "/m20/fire_standoff_pose", latched_qos)
        self.fire_done_pub = self.create_publisher(Bool, "/m20/fire_extinguish_done", latched_qos)
        self.gait_seq = 0
        self._last_fire_aim_flag = None
        self._set_fire_aim_flag(False)
        self.fire_done_pub.publish(Bool(data=False))

        self.create_subscription(MotionInfo, "/MOTION_INFO", self._on_motion_info, qos_profile_sensor_data)
        self.create_subscription(MotionState, "/MOTION_STATE", self._on_motion_state, qos_profile_sensor_data)
        self.create_subscription(StdMsgInt32, "/HES_STATUS", self._on_hes, qos_profile_sensor_data)
        self.create_subscription(Imu, "/IMU", self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/lio/odom", self._on_odom, qos_profile_sensor_data)

        self._stop_evt = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("0.0.0.0", self.udp_port))
        self._sock.settimeout(0.2)
        self._udp_thread = threading.Thread(target=self._udp_loop, daemon=True)
        self._udp_thread.start()

        # 20 Hz control output loop
        self.create_timer(0.05, self._on_timer)
        self.get_logger().info(f"M20AimBridge listening on UDP 0.0.0.0:{self.udp_port} -> /STEER & /NAV_CMD")

    def _on_motion_info(self, msg):
        d = getattr(msg, "data", None)
        if d is None:
            return
        with self._lock:
            ms = getattr(d, "motion_state", None)
            if ms is not None and hasattr(ms, "state"):
                self.motion_state = int(ms.state)
            g = getattr(d, "gait", None)
            if g is not None and hasattr(g, "gait"):
                self.gait = int(g.gait)
            if hasattr(d, "height"):
                self.height = round(float(d.height), 3)
            self.last_info_mono = time.monotonic()

    def _on_motion_state(self, msg):
        d = getattr(msg, "data", None)
        if d is not None and hasattr(d, "state"):
            with self._lock:
                self.motion_state = int(d.state)
                self.last_info_mono = time.monotonic()

    def _on_hes(self, msg):
        val = getattr(msg, "value", None)
        if val is None:
            val = getattr(msg, "data", 0)
        with self._lock:
            self.hes_active = bool(int(val) != 0)

    def _on_imu(self, msg):
        q = msg.orientation
        r, p, y = quat_to_rpy_deg(q.x, q.y, q.z, q.w)
        with self._lock:
            self.imu_rpy_deg = [round(r, 2), round(p, 2), round(y, 2)]
            self.last_imu_mono = time.monotonic()

    def _on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        _, _, yaw_deg = quat_to_rpy_deg(q.x, q.y, q.z, q.w)
        with self._lock:
            self.odom_pose_world = (float(p.x), float(p.y), float(p.z), math.radians(yaw_deg))
            self.last_odom_mono = time.monotonic()

    def _publish_pose_stamped(self, pub, x: float, y: float, z: float, yaw_rad: float, frame_id: str = "world"):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = float(z)
        half = 0.5 * float(yaw_rad)
        msg.pose.orientation.x = 0.0
        msg.pose.orientation.y = 0.0
        msg.pose.orientation.z = math.sin(half)
        msg.pose.orientation.w = math.cos(half)
        pub.publish(msg)

    def _handle_fire_pose(self, req: dict) -> dict:
        """Transform Orin base_link fire pose -> world frame using live /lio/odom and publish ROS 2 fire topics."""
        now_m = time.monotonic()
        with self._lock:
            odom = self.odom_pose_world
            odom_valid = (odom is not None) and ((now_m - self.last_odom_mono) < 2.0)

        out = dict(req)
        out.pop("cmd", None)
        fb = req.get("fire_base") if isinstance(req.get("fire_base"), dict) else None
        standoff_m = float(req.get("standoff_m", 1.2))
        fire_world = None
        standoff_world = None
        robot_world = None

        if odom_valid and odom is not None:
            rx, ry, rz, ryaw = odom
            robot_world = {
                "x": round(rx, 3), "y": round(ry, 3), "z": round(rz, 3),
                "yaw": round(ryaw, 4), "yaw_deg": round(math.degrees(ryaw), 2),
            }
            if fb is not None and req.get("detected", True):
                bx = float(fb.get("x", 0.0))
                by = float(fb.get("y", 0.0))
                bz = float(fb.get("z", 0.0))
                byaw = float(fb.get("yaw", fb.get("yaw_rad", math.atan2(by, bx))))
                cy, sy = math.cos(ryaw), math.sin(ryaw)
                wx = rx + cy * bx - sy * by
                wy = ry + sy * bx + cy * by
                wz = rz + bz
                wyaw = math.atan2(math.sin(ryaw + byaw), math.cos(ryaw + byaw))
                half = 0.5 * wyaw
                q_xyzw = [0.0, 0.0, round(math.sin(half), 5), round(math.cos(half), 5)]

                d_xy = math.hypot(wx - rx, wy - ry)
                if d_xy > standoff_m:
                    swx = wx - standoff_m * math.cos(wyaw)
                    swy = wy - standoff_m * math.sin(wyaw)
                else:
                    swx, swy = rx, ry

                fire_world = {
                    "frame_id": "world",
                    "x": round(wx, 3), "y": round(wy, 3), "z": round(wz, 3),
                    "yaw": round(wyaw, 4), "yaw_rad": round(wyaw, 4),
                    "yaw_deg": round(math.degrees(wyaw), 2),
                    "quat_xyzw": q_xyzw,
                }
                standoff_world = {
                    "frame_id": "world",
                    "x": round(swx, 3), "y": round(swy, 3), "z": round(rz, 3),
                    "yaw": round(wyaw, 4), "yaw_rad": round(wyaw, 4),
                    "yaw_deg": round(math.degrees(wyaw), 2),
                    "quat_xyzw": q_xyzw,
                }
                self._publish_pose_stamped(self.fire_pose_pub, wx, wy, wz, wyaw, "world")
                self._publish_pose_stamped(self.fire_standoff_pub, swx, swy, rz, wyaw, "world")

        out["odom_valid"] = odom_valid
        out["fire_world"] = fire_world
        out["standoff_world"] = standoff_world
        out["robot_pose_world"] = robot_world
        with self._lock:
            self.last_fire_alert = out
        self.fire_alert_pub.publish(String(data=json.dumps(out, ensure_ascii=False)))
        return {
            "ok": True,
            "odom_valid": odom_valid,
            "fire_world": fire_world,
            "standoff_world": standoff_world,
            "robot_pose_world": robot_world,
        }

    def _status_dict(self) -> dict:
        now_m = time.monotonic()
        with self._lock:
            info_age = round(now_m - self.last_info_mono, 2) if self.last_info_mono > 0 else None
            return {
                "ok": True,
                "ts": round(time.time(), 3),
                "motion_state": self.motion_state,
                "is_rl_ready": (self.motion_state == STATE_RL_CONTROL) and (not self.hes_active),
                "gait": self.gait,
                "height_m": self.height,
                "hes_active": self.hes_active,
                "info_age_s": info_age,
                "imu_rpy_deg": list(self.imu_rpy_deg),
                "active": self.active,
                "releasing": self.releasing,
                "dryrun": self.dryrun,
                "channel": self.channel,
                "yaw_out": round(self.cur_yaw, 3),
                "pitch_out": round(self.cur_pitch, 3),
                "z_out": round(self.cur_z, 3),
                "block_reason": self.block_reason,
            }

    def _udp_loop(self):
        while not self._stop_evt.is_set():
            try:
                raw, addr = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception:
                continue

            cmd = str(req.get("cmd") or "ping").lower()
            now_m = time.monotonic()
            if cmd == "aim":
                yaw = float(req.get("yaw", 0.0))
                pitch = float(req.get("pitch", 0.0))
                z_val = float(req.get("z", 0.0))
                if not math.isfinite(yaw):
                    yaw = 0.0
                if not math.isfinite(pitch):
                    pitch = 0.0
                if not math.isfinite(z_val):
                    z_val = 0.0
                ch = str(req.get("channel") or "steer_dual")
                if ch not in ("steer_dual", "nav_plus_steer"):
                    ch = "steer_dual"
                dry = bool(req.get("dryrun", False))
                with self._lock:
                    self.active = True
                    self.releasing = False
                    self.release_zero_ticks = 0
                    self.channel = ch
                    self.dryrun = dry
                    self.target_yaw = max(-self.max_abs_yaw, min(self.max_abs_yaw, yaw))
                    self.target_pitch = max(-self.max_abs_pitch, min(self.max_abs_pitch, pitch))
                    self.target_z = max(-self.max_abs_z, min(0.50, z_val))
                    self.last_cmd_mono = now_m
            elif cmd == "set_gait":
                target_gait = int(req.get("gait", 0))
                dry = bool(req.get("dryrun", False))
                if target_gait == 61441 and not dry:
                    self._set_fire_aim_flag(True)
                if target_gait > 0 and not dry:
                    with self._lock:
                        can_switch = (self.motion_state == STATE_RL_CONTROL) and (not self.hes_active)
                        self.target_yaw = 0.0
                    if can_switch:
                        self._publish_gait(target_gait)
                if target_gait != 61441 and not self.active and not self.releasing:
                    self._set_fire_aim_flag(False)
            elif cmd == "stop":
                with self._lock:
                    if self.active or abs(self.cur_yaw) > 1e-3 or abs(self.cur_pitch) > 1e-3 or abs(self.cur_z) > 1e-3:
                        self.active = False
                        self.releasing = True
                        self.release_zero_ticks = 0
                        self.target_yaw = 0.0
                        self.target_pitch = 0.0
                        self.target_z = 0.0
                    else:
                        self.active = False
                        self.releasing = False
            elif cmd == "fire_pose":
                resp = self._handle_fire_pose(req)
                try:
                    self._sock.sendto(json.dumps(resp, ensure_ascii=False).encode("utf-8"), addr)
                except OSError:
                    pass
                continue
            elif cmd == "extinguish_done":
                self.fire_done_pub.publish(Bool(data=True))
                done_msg = {
                    "schema": "m20_orin_fire_pose/v2",
                    "event": "extinguish_done",
                    "fire_id": req.get("fire_id", ""),
                    "extinguish_done": True,
                    "ts": round(time.time(), 3),
                }
                self.fire_alert_pub.publish(String(data=json.dumps(done_msg, ensure_ascii=False)))
                self.get_logger().info(f"Published /m20/fire_extinguish_done = True (fire_id={req.get('fire_id', '')})")
                try:
                    self._sock.sendto(json.dumps({"ok": True, "extinguish_done": True}).encode("utf-8"), addr)
                except OSError:
                    pass
                continue
            elif cmd == "fire_clear":
                self.fire_done_pub.publish(Bool(data=False))
                clr_msg = {
                    "schema": "m20_orin_fire_pose/v2",
                    "event": "fire_cleared",
                    "detected": False,
                    "ts": round(time.time(), 3),
                }
                self.fire_alert_pub.publish(String(data=json.dumps(clr_msg, ensure_ascii=False)))
                with self._lock:
                    self.last_fire_alert = None
                try:
                    self._sock.sendto(json.dumps({"ok": True, "cleared": True}).encode("utf-8"), addr)
                except OSError:
                    pass
                continue

            resp = self._status_dict()
            try:
                self._sock.sendto(json.dumps(resp).encode("utf-8"), addr)
            except OSError:
                pass

    def _set_fire_aim_flag(self, flag: bool):
        if self._last_fire_aim_flag != bool(flag):
            self._last_fire_aim_flag = bool(flag)
            self.fire_aim_pub.publish(Bool(data=bool(flag)))
            self.get_logger().info(f"Published /m20/fire_aim_active = {bool(flag)}")

    def _publish_gait(self, gait_code: int):
        self.gait_seq += 1
        now_ns = self.get_clock().now().nanoseconds
        msg = Gait()
        msg.header.frame_id = self.gait_seq
        msg.header.timestamp.sec = int(now_ns // 1_000_000_000)
        msg.header.timestamp.nsec = int(now_ns % 1_000_000_000)
        msg.data.gait = int(gait_code)
        self.gait_pub.publish(msg)
        self.get_logger().info(f"Published /GAIT = 0x{gait_code:X} ({gait_code})")

    def _publish_cmd(self, yaw_val: float, pitch_val: float, z_val: float, channel: str, dryrun: bool):
        if dryrun:
            return
        self.frame_seq += 1
        now_ns = self.get_clock().now().nanoseconds
        sec = int(now_ns // 1_000_000_000)
        nsec = int(now_ns % 1_000_000_000)

        if channel == "nav_plus_steer":
            nav = NavCmd()
            nav.header.frame_id = self.frame_seq
            nav.header.timestamp.sec = sec
            nav.header.timestamp.nsec = nsec
            nav.data.x_vel = 0.0
            nav.data.y_vel = 0.0
            nav.data.yaw_vel = float(yaw_val)
            self.nav_pub.publish(nav)

            st = Steer()
            st.header.frame_id = self.frame_seq
            st.header.timestamp.sec = sec
            st.header.timestamp.nsec = nsec
            st.data.x = 0.0
            st.data.y = 0.0
            st.data.z = float(z_val)
            st.data.roll = 0.0
            st.data.pitch = float(pitch_val)
            st.data.yaw = 0.0
            self.steer_pub.publish(st)
        else:
            st = Steer()
            st.header.frame_id = self.frame_seq
            st.header.timestamp.sec = sec
            st.header.timestamp.nsec = nsec
            st.data.x = 0.0
            st.data.y = 0.0
            st.data.z = float(z_val)
            st.data.roll = 0.0
            st.data.pitch = float(pitch_val)
            st.data.yaw = float(yaw_val)
            self.steer_pub.publish(st)

    @staticmethod
    def _slew(cur: float, tgt: float, rate: float, dt: float) -> float:
        delta = tgt - cur
        step = rate * dt
        if abs(delta) <= step:
            return tgt
        return cur + math.copysign(step, delta)

    def _on_timer(self):
        now_m = time.monotonic()
        dt = max(0.01, min(0.2, now_m - self.last_tick_mono))
        self.last_tick_mono = now_m

        with self._lock:
            if self.active and (now_m - self.last_cmd_mono) > self.watchdog_sec:
                self.active = False
                self.releasing = True
                self.release_zero_ticks = 0
                self.target_yaw = 0.0
                self.target_pitch = 0.0
                self.target_z = 0.0

            if not self.active and not self.releasing:
                self.cur_yaw = 0.0
                self.cur_pitch = 0.0
                self.cur_z = 0.0
                self.block_reason = ""
                if self.gait != 61441:
                    self._set_fire_aim_flag(False)
                return

            if not self.dryrun:
                self._set_fire_aim_flag(True)

            # Safety gate (skip only in dryrun)
            if not self.dryrun:
                if self.hes_active:
                    self.block_reason = "hes_estop"
                    self.cur_yaw = 0.0
                    self.cur_pitch = 0.0
                    self.cur_z = 0.0
                    self.active = False
                    self.releasing = False
                    return
                if self.motion_state != STATE_RL_CONTROL:
                    self.block_reason = f"not_rl_state(state={self.motion_state})"
                    self.cur_yaw = 0.0
                    self.cur_pitch = 0.0
                    self.cur_z = 0.0
                    self.active = False
                    self.releasing = False
                    return
            self.block_reason = ""

            if self.active:
                self.cur_yaw = self._slew(self.cur_yaw, self.target_yaw, self.max_rate_yaw, dt)
                self.cur_pitch = self._slew(self.cur_pitch, self.target_pitch, self.max_rate_pitch, dt)
                self.cur_z = self._slew(self.cur_z, self.target_z, self.max_rate_z, dt)
                out_y, out_p, out_z = self.cur_yaw, self.cur_pitch, self.cur_z
                ch, dry = self.channel, self.dryrun
            else:
                # Releasing: zero yaw, gently ramp pitch & height z back to 0.0, send 4 zero frames & stop
                self.cur_yaw = 0.0
                self.cur_pitch = self._slew(self.cur_pitch, 0.0, 1.2, dt)
                self.cur_z = self._slew(self.cur_z, 0.0, 1.2, dt)
                out_y, out_p, out_z = self.cur_yaw, self.cur_pitch, self.cur_z
                ch, dry = self.channel, self.dryrun
                if abs(self.cur_pitch) < 1e-3 and abs(self.cur_z) < 1e-3:
                    self.cur_pitch = 0.0
                    self.cur_z = 0.0
                    self.release_zero_ticks += 1
                    if self.release_zero_ticks >= 4:
                        self.releasing = False

        self._publish_cmd(out_y, out_p, out_z, ch, dry)

    def shutdown(self):
        self._stop_evt.set()
        try:
            self._sock.close()
        except OSError:
            pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=9110)
    args = p.parse_args()
    rclpy.init()
    node = M20AimBridgeNode(udp_port=args.port)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
