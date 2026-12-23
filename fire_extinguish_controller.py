#!/usr/bin/env python3
"""Dual-Thermal Simultaneous Yaw+Pitch Auto-Aim & Persistent-Posture Extinguish Controller.

Behavior:
  1. Click "🔥 一键灭火":
     - Enters 0xF001 body-pose mode and aims BOTH Yaw and Pitch SIMULTANEOUSLY so the dual-camera
       average hottest spot (u_avg, v_avg) aligns with image center (320, 256).
     - Only falls back to a brief 0x1001 walking turn if horizontal offset is extreme (>160 px)
       or if 0xF001 in-place yaw reaches its mechanical twist limit.
     - Uses smooth fine-approach Pitch/Yaw rate laws (no abrupt bang-bang kicks) + hysteresis
       deadband so Pitch settles tightly (~3-5 px) without bobbing or hunting.
  2. Once centered within (tol_x_px, tol_y_px) for lock_hold_sec AND both cameras >= min_fire_temp_c:
     - Triggers SolenoidDriver pulse while actively holding IMU Pitch & Yaw.
     - After firing finishes, transitions into persistent HOLDING state: continuously maintains
       the aimed 0xF001 posture with silky-smooth anti-drift IMU hold (and gentle re-tracking only
       if the hot target moves significantly outside the wider hysteresis hold band).
  3. Click "🛑 停止灭火" (or press Space/Esc):
     - Immediately de-energizes solenoid, zeroes /STEER, and restores original walking gait (0x1001)
       so the robot cleanly returns to its original level posture.
"""
import json
import math
import socket
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from solenoid_driver import SolenoidDriver

GAIT_WALK_BASIC = 0x1001   # 4097
GAIT_POSE_PITCH = 0xF001   # 61441


def _wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def find_subpixel_hottest(tm: np.ndarray, roi: Optional[Tuple[int, int, int, int]] = None) -> Tuple[float, float, float]:
    """Return temperature-weighted sub-pixel (u, v, max_c) around the highest-temperature peak.

    Uses a light 3x3 box score to avoid single dead/hot-pixel spikes beating a real hot target,
    while reporting the true peak temperature and sub-pixel weighted centroid.
    """
    h, w = tm.shape
    if roi is not None:
        rx0, ry0, rx1, ry1 = roi
        rx0 = max(0, min(w - 1, int(rx0)))
        ry0 = max(0, min(h - 1, int(ry0)))
        rx1 = max(rx0 + 1, min(w, int(rx1)))
        ry1 = max(ry0 + 1, min(h, int(ry1)))
        sub = tm[ry0:ry1, rx0:rx1]
    else:
        rx0, ry0 = 0, 0
        sub = tm

    sh, sw = sub.shape
    if sh >= 3 and sw >= 3:
        smooth = cv2.blur(sub.astype(np.float32), (3, 3))
        idx = int(np.argmax(smooth))
    else:
        idx = int(np.argmax(sub))
    ly, lx = divmod(idx, sw)
    py, px = ry0 + ly, rx0 + lx

    # Refine to the true hottest pixel within a 5x5 neighborhood around the smoothed peak
    x0, x1 = max(rx0, px - 2), min(rx0 + sw, px + 3)
    y0, y1 = max(ry0, py - 2), min(ry0 + sh, py + 3)
    patch = tm[y0:y1, x0:x1]
    p_idx = int(np.argmax(patch))
    dy, dx = divmod(p_idx, patch.shape[1])
    px, py = x0 + dx, y0 + dy
    max_c = float(tm[py, px])

    x0, x1 = max(rx0, px - 2), min(rx0 + sw, px + 3)
    y0, y1 = max(ry0, py - 2), min(ry0 + sh, py + 3)
    patch = tm[y0:y1, x0:x1]
    med = float(np.median(tm))
    floor_c = max_c - max(2.5, 0.12 * max(0.0, max_c - med))
    mask = patch >= floor_c
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return float(px), float(py), max_c
    vals = patch[mask]
    weights = np.maximum(0.1, vals - floor_c + 0.2)
    cu = float(x0) + float(np.sum(xs * weights) / np.sum(weights))
    cv_y = float(y0) + float(np.sum(ys * weights) / np.sum(weights))
    return cu, cv_y, max_c


def find_stereo_hottest_target(
    tm1: np.ndarray,
    tm2: np.ndarray,
    min_temp_c: float,
) -> dict:
    """When multiple thermal targets exist, ALWAYS lock both cameras onto the SINGLE highest-temperature target.

    1. Find the global hottest peak in Left (tm1) and Right (tm2).
    2. If both cameras already point to the same stereo object (|v1-v2| <= 45 px and disparity u1-u2 in [-30, 190] px),
       use their stereo average directly.
    3. If Left and Right picked DIFFERENT targets, pick the globally hotter camera as dominant and search the other
       camera ONLY within the stereo epipolar band of that highest-temperature target!
    4. If the highest-temperature target is near the FOV edge (only visible in one camera), steer using the dominant
       camera until both cameras see it (can_fire=False until both cameras confirm it).
    """
    h, w = tm1.shape
    u1, v1, c1 = find_subpixel_hottest(tm1)
    u2, v2, c2 = find_subpixel_hottest(tm2)

    def _is_stereo_pair(lu: float, lv: float, ru: float, rv: float) -> bool:
        return (abs(lv - rv) <= 45.0) and (-30.0 <= (lu - ru) <= 190.0)

    stereo_matched = _is_stereo_pair(u1, v1, u2, v2)
    dominant = "both"

    if not stereo_matched:
        if c1 >= c2:
            dominant = "left"
            roi_r = (u1 - 190.0, v1 - 45.0, u1 + 30.0, v1 + 45.0)
            if roi_r[2] > 2 and roi_r[0] < (w - 2):
                u2_m, v2_m, c2_m = find_subpixel_hottest(tm2, roi=roi_r)
                med2 = float(np.median(tm2))
                if c2_m >= min_temp_c and (c2_m >= med2 + 2.5 or c2_m >= c1 - 12.0):
                    u2, v2, c2 = u2_m, v2_m, c2_m
                    stereo_matched = True
        else:
            dominant = "right"
            roi_l = (u2 - 30.0, v2 - 45.0, u2 + 190.0, v2 + 45.0)
            if roi_l[2] > 2 and roi_l[0] < (w - 2):
                u1_m, v1_m, c1_m = find_subpixel_hottest(tm1, roi=roi_l)
                med1 = float(np.median(tm1))
                if c1_m >= min_temp_c and (c1_m >= med1 + 2.5 or c1_m >= c2 - 12.0):
                    u1, v1, c1 = u1_m, v1_m, c1_m
                    stereo_matched = True

    if stereo_matched:
        u_avg = 0.5 * (u1 + u2)
        v_avg = 0.5 * (v1 + v2)
        hot_ok = (c1 >= min_temp_c) and (c2 >= min_temp_c)
        can_fire = hot_ok
    else:
        if dominant == "left":
            u_avg, v_avg = u1, v1
            hot_ok = c1 >= min_temp_c
        else:
            u_avg, v_avg = u2, v2
            hot_ok = c2 >= min_temp_c
        can_fire = False

    return {
        "u1": u1, "v1": v1, "c1": c1,
        "u2": u2, "v2": v2, "c2": c2,
        "u_avg": u_avg, "v_avg": v_avg,
        "hot_ok": hot_ok,
        "can_fire": can_fire,
        "stereo_matched": stereo_matched,
        "dominant": dominant,
    }


class FireExtinguishController:
    ACTIVE_STATES = ("ALIGN_YAW", "COARSE_YAW", "SWITCH_POSE_GAIT", "ALIGN_HEIGHT", "ALIGN_YAW_FINE", "ALIGN_PITCH", "AIMING_SIMUL", "LOCKING", "FIRING", "HOLDING")

    def __init__(
        self,
        cams: Dict,
        solenoid: SolenoidDriver,
        gos_ip: str = "10.21.31.104",
        gos_aim_port: int = 9110,
        config_path: Optional[Path] = None,
    ):
        self.cams = cams
        self.solenoid = solenoid
        self.gos_ip = gos_ip
        self.gos_aim_port = int(gos_aim_port)
        self.config_path = Path(config_path) if config_path else None

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._abort_evt = threading.Event()
        self._sol_abort_evt = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(0.18)

        # Persisted control parameters (loaded from fire_aim_config.json if present)
        self.cfg = {
            "min_fire_temp_c": 80.0,
            "aim_offset_y_px": 15.0,
            "tol_x_px": 24.0,
            "tol_y_px": 18.0,
            "lock_hold_sec": 3.0,
            "aim_timeout_sec": 25.0,
            "kp_yaw": 0.9,
            "min_yaw": 0.22,
            "max_yaw": 0.45,
            "kp_pitch": 0.99,
            "ki_pitch": 0.2,
            "max_pitch": 1.05,
            "invert_yaw": False,
            "invert_pitch": False,
            "channel": "steer_dual",
            "dryrun": False,
            "allow_pitch_sat_fire": True,
        }
        self._load_config()

        # State machine:
        # IDLE | COARSE_YAW | SWITCH_POSE_GAIT | AIMING_SIMUL | LOCKING | FIRING | HOLDING | ABORTED | ERROR
        self.state = "IDLE"
        self.auto_fire = False
        self.status_msg = "待命：点击「🎯 一键火源定位」同步瞄准最高温火源并保持姿态；点击「🔥 一键灭火」单独激活电磁阀 (DO1)"
        self.aim_started_ts = 0.0
        self.orig_gait = None
        self.gait_switch_started_mono = 0.0
        self.gait_settled_mono = 0.0
        self.last_gait_req_mono = 0.0
        self.lock_since_mono = 0.0
        self.lost_since_mono = 0.0
        self.fired_once = False
        self.last_fire_note = ""
        self.yaw_cmd = 0.0
        self.pitch_cmd = 0.0
        self.z_cmd = 0.0
        self._yaw_hold_cmd = 0.0
        self._locked_p_cmd: Optional[float] = None
        self._need_frame_after_ts: float = 0.0
        self._frame_wait_started: float = 0.0
        self.calibrated_range_m: Optional[float] = None
        self.calibrated_range_ts: float = 0.0
        self._height_done = False
        self._yaw_fine_done = False
        self._yaw_fine_steps = 0
        self._yaw_fine_started = 0.0
        self._pitch_used = False

        # IMU-guided simultaneous aiming & silky-smooth holding state
        self._coarse_yaw_target: Optional[float] = None
        self._coarse_settle_until: float = 0.0
        self._coarse_move_started: float = 0.0
        self._yaw_stage_started: float = 0.0
        self._yaw_trim_count: int = 0
        self._in_pose_mode: bool = False

        self._pose_pitch_target: Optional[float] = None
        self._pose_yaw_target: Optional[float] = None
        self._pose_settle_until: float = 0.0
        self._pose_move_started: float = 0.0
        self._pose_last_imu_p: Optional[float] = None
        self._pose_last_imu_y: Optional[float] = None
        self._pose_pitch_stuck_since: float = 0.0
        self._pose_yaw_stuck_since: float = 0.0
        self._pose_pitch_int: float = 0.0

        # Persistent posture hold targets + continuous anti-sag PI biases
        self._hold_imu_p: Optional[float] = None
        self._hold_imu_y: Optional[float] = None
        self._hold_p_bias: float = 0.0
        self._hold_y_correcting: bool = False
        self._hold_drift_since: float = 0.0

        # Live full-res 640x512 vision telemetry
        self.vision = {
            "valid": False,
            "left_uv": None,
            "right_uv": None,
            "left_max_c": None,
            "right_max_c": None,
            "avg_uv": None,
            "err_x_px": None,
            "err_y_px": None,
            "err_yaw_deg": None,
            "err_pitch_deg": None,
            "aligned_x": False,
            "aligned_y": False,
            "aligned": False,
        }

        self.gos_bridge_online = False
        self.gos_telem: Dict = {}
        self._last_ping_mono = 0.0
        self._last_tick_mono = time.monotonic()

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _load_config(self):
        if self.config_path and self.config_path.is_file():
            try:
                loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.cfg.update(loaded)
            except Exception:
                pass

    def _save_config(self):
        if self.config_path:
            try:
                self.config_path.parent.mkdir(parents=True, exist_ok=True)
                self.config_path.write_text(json.dumps(self.cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

    def stop_service(self):
        self._abort_evt.set()
        self._stop_evt.set()
        self._send_gos({"cmd": "stop"})
        try:
            self._sock.close()
        except OSError:
            pass

    def _send_gos(self, payload: dict) -> Optional[dict]:
        try:
            raw = json.dumps(payload).encode("utf-8")
            self._sock.sendto(raw, (self.gos_ip, self.gos_aim_port))
            data, _ = self._sock.recvfrom(4096)
            resp = json.loads(data.decode("utf-8"))
            with self._lock:
                self.gos_bridge_online = True
                self.gos_telem = resp
            return resp
        except Exception:
            with self._lock:
                self.gos_bridge_online = False
            return None

    def _restore_gait_if_needed(self):
        with self._lock:
            dry = bool(self.cfg.get("dryrun"))
            cur_gait = self.gos_telem.get("gait")
            orig_g = self.orig_gait
            self.orig_gait = None
        if not dry and cur_gait == GAIT_POSE_PITCH:
            # Always step through 0x1001 (standard_basic) so M20 Pro cleanly exits 0xF001 and levels to 0 deg!
            time.sleep(0.25)
            for _ in range(3):
                r = self._send_gos({"cmd": "set_gait", "gait": GAIT_WALK_BASIC, "dryrun": False})
                time.sleep(0.35)
                if r and r.get("gait") == GAIT_WALK_BASIC:
                    break
            # Restore original navigation gait (e.g. 0x3003) if it differed from 0x1001
            if orig_g and orig_g not in (GAIT_WALK_BASIC, GAIT_POSE_PITCH):
                time.sleep(0.25)
                self._send_gos({"cmd": "set_gait", "gait": int(orig_g), "dryrun": False})

    def update_config(self, body: dict) -> dict:
        with self._lock:
            for k in (
                "min_fire_temp_c", "aim_offset_y_px", "tol_x_px", "tol_y_px", "lock_hold_sec", "aim_timeout_sec",
                "kp_yaw", "min_yaw", "max_yaw", "kp_pitch", "ki_pitch", "max_pitch",
            ):
                if k in body:
                    self.cfg[k] = float(body[k])
            for k in ("invert_yaw", "invert_pitch", "dryrun", "allow_pitch_sat_fire"):
                if k in body:
                    self.cfg[k] = bool(body[k])
            if body.get("channel") in ("steer_dual", "nav_plus_steer"):
                self.cfg["channel"] = body["channel"]
            self._save_config()
        return {"ok": True, "fire_ctrl": self.status()}

    def start_extinguish(self, auto_fire: bool = False) -> dict:
        with self._lock:
            if self.state in self.ACTIVE_STATES:
                return {"ok": False, "error": "火源定位正在运行中（点击停止可退出并恢复原始姿态）"}
            v = dict(self.vision)
            cfg = dict(self.cfg)
            if not v["valid"]:
                return {
                    "ok": False,
                    "error": f"当前未检测到达到 {cfg['min_fire_temp_c']:.0f}°C 的双目高温火源（左 {v['left_max_c']}°C / 右 {v['right_max_c']}°C）",
                }
            self._abort_evt.clear()
            self.auto_fire = bool(auto_fire)
            cur_gait = self.gos_telem.get("gait")
            self.orig_gait = cur_gait if (cur_gait and cur_gait != GAIT_POSE_PITCH) else GAIT_WALK_BASIC
            now_m = time.monotonic()
            self.aim_started_ts = now_m
            self.gait_switch_started_mono = now_m
            self.gait_settled_mono = 0.0
            self.last_gait_req_mono = 0.0
            self.lock_since_mono = 0.0
            self.lost_since_mono = 0.0
            self.fired_once = False
            self.last_fire_note = ""
            self.yaw_cmd = 0.0
            self.pitch_cmd = 0.0
            self.z_cmd = 0.0
            self._yaw_hold_cmd = 0.0
            self._locked_p_cmd = None
            self._need_frame_after_ts = 0.0
            self._frame_wait_started = 0.0
            self._height_done = False
            self._yaw_fine_done = False
            self._yaw_fine_steps = 0
            self._yaw_fine_started = 0.0
            self._pitch_used = False

            self._coarse_yaw_target = None
            self._coarse_settle_until = 0.0
            self._coarse_move_started = 0.0
            self._yaw_stage_started = now_m
            self._yaw_trim_count = 0
            self._in_pose_mode = False
            self._pose_pitch_target = None
            self._pose_yaw_target = None
            self._pose_settle_until = 0.0
            self._pose_move_started = 0.0
            self._pose_last_imu_p = None
            self._pose_last_imu_y = None
            self._pose_pitch_stuck_since = 0.0
            self._pose_yaw_stuck_since = 0.0
            self._pose_pitch_int = 0.0
            self._hold_imu_p = None
            self._hold_imu_y = None
            self._hold_p_bias = 0.0
            self._hold_y_correcting = False
            self._hold_drift_since = 0.0

            # Strict 5-step sequence (NO pre-squat yaw offset):
            # 1) Precise Yaw alignment to err_x=0 -> 2) One-shot relative height mapping ->
            # 3) Gentle Yaw micro-trim -> 4) Slow Pitch trim -> 5) Statue-still lock!
            yaw_init_tol = min(float(cfg["tol_x_px"]), 10.0)
            if abs(float(v["err_x_px"])) > yaw_init_tol:
                self.state = "ALIGN_YAW"
                self.status_msg = f"🎯 步骤 1/5：精准对齐 Yaw (Δx={v['err_x_px']:+.0f}px，无下蹲预补偿)..."
            elif abs(float(v["err_y_px"])) > float(cfg["tol_y_px"]):
                self.state = "SWITCH_POSE_GAIT"
                self.status_msg = "🎯 步骤 2/5：Yaw 已居中，切入 0xF001 执行一次性站高映射..."
            else:
                self.state = "ALIGN_YAW"
                self.status_msg = f"🎯 双轴已接近中心 (Δx={v['err_x_px']:+.0f}, Δy={v['err_y_px']:+.0f}px)，进入锁定核对..."
        return {"ok": True, "fire_ctrl": self.status()}

    def abort(self, reason: str = "用户停止定位并恢复原始姿态") -> dict:
        self._abort_evt.set()
        self._sol_abort_evt.set()
        with self._lock:
            was_running = self.state in self.ACTIVE_STATES
            self.yaw_cmd = 0.0
            self.pitch_cmd = 0.0
            self.z_cmd = 0.0
            self._yaw_hold_cmd = 0.0
            self._locked_p_cmd = None
            self._need_frame_after_ts = 0.0
            self._frame_wait_started = 0.0
            self._height_done = False
            self._yaw_fine_done = False
            self._yaw_fine_steps = 0
            self._yaw_fine_started = 0.0
            self._pitch_used = False
            self._hold_imu_p = None
            self._hold_imu_y = None
            self.state = "IDLE"
            self.status_msg = f"✅ 已退出火源定位并恢复原始姿态（{reason}）" if was_running else "待命"
        self._send_gos({"cmd": "stop"})
        if self.solenoid.energized:
            self.solenoid.set_state(False)
        threading.Thread(target=self._restore_gait_if_needed, daemon=True).start()
        return {"ok": True, "fire_ctrl": self.status()}

    def trigger_solenoid_only(self) -> dict:
        """Standalone 「🔥 一键灭火」: ONLY triggers/stops the electromagnetic valve (never moves robot!).
        Works both when IDLE and while HOLDING an aimed posture from 「🎯 一键火源定位」."""
        if self.solenoid.energized:
            self._sol_abort_evt.set()
            ok, msg = self.solenoid.set_state(False)
            return {"ok": ok, "action": "stopped", "message": f"🛑 电磁阀已立即断开 ({msg})", "solenoid": self.solenoid.status()}
        self._sol_abort_evt.clear()
        dur = float(self.solenoid.cfg.get("pulse_sec", 2.0))

        def _worker():
            self.solenoid.trigger_pulse(duration_sec=dur, abort_event=self._sol_abort_evt)

        threading.Thread(target=_worker, daemon=True).start()
        time.sleep(0.08)
        st = self.solenoid.status()
        if st.get("last_error"):
            return {"ok": False, "action": "error", "error": st["last_error"], "solenoid": st}
        return {
            "ok": True,
            "action": "triggered",
            "message": f"🔥 电磁阀已激活（DO{int(st['config'].get('coil_addr', 0)) + 1}，持续 {dur:.1f}s 自动断开，再点可立即关闭）",
            "solenoid": st,
        }

    def test_solenoid(self) -> dict:
        return self.trigger_solenoid_only()

    def status(self) -> dict:
        with self._lock:
            lock_prog = 0.0
            if self.state == "LOCKING" and self.lock_since_mono > 0:
                lock_prog = min(1.0, (time.monotonic() - self.lock_since_mono) / max(0.1, self.cfg["lock_hold_sec"]))
            return {
                "state": self.state,
                "active": self.state in self.ACTIVE_STATES,
                "status_msg": self.status_msg,
                "lock_progress": round(lock_prog, 2),
                "fired_once": self.fired_once,
                "yaw_cmd": round(self.yaw_cmd, 3),
                "pitch_cmd": round(self.pitch_cmd, 3),
                "z_cmd": round(self.z_cmd, 3),
                "vision": dict(self.vision),
                "config": dict(self.cfg),
                "gos_bridge_online": self.gos_bridge_online,
                "gos_telem": dict(self.gos_telem),
                "solenoid": self.solenoid.status(),
            }

    def _update_vision(self) -> dict:
        s1 = self.cams["cam1"].snapshot_raw()
        s2 = self.cams["cam2"].snapshot_raw()
        tm1, tm2 = s1.get("temp_map"), s2.get("temp_map")
        with self._lock:
            cfg = dict(self.cfg)
        if tm1 is None or tm2 is None:
            v = {
                "valid": False, "left_uv": None, "right_uv": None,
                "left_max_c": None, "right_max_c": None, "avg_uv": None,
                "err_x_px": None, "err_y_px": None, "err_yaw_deg": None, "err_pitch_deg": None,
                "aligned_x": False, "aligned_y": False, "aligned": False,
            }
            with self._lock:
                self.vision = v
            return v

        res = find_stereo_hottest_target(tm1, tm2, float(cfg["min_fire_temp_c"]))
        u1, v1, c1 = res["u1"], res["v1"], res["c1"]
        u2, v2, c2 = res["u2"], res["v2"], res["c2"]
        u_hot, v_hot = res["u_avg"], res["v_avg"]
        # Aim directly below the highest-temperature peak by aim_offset_y_px (default +15 px downward in image)
        off_y = float(cfg.get("aim_offset_y_px", 15.0))
        u_aim = u_hot
        v_aim = max(0.0, min(511.0, v_hot + off_y))
        err_x = u_aim - 320.0
        err_y = v_aim - 256.0
        err_yaw_deg = math.degrees(math.atan2(err_x, 838.0))
        err_pitch_deg = math.degrees(math.atan2(err_y, 838.0))
        hot_ok = bool(res["hot_ok"])
        can_fire = bool(res["can_fire"])
        ax = hot_ok and (abs(err_x) <= cfg["tol_x_px"])
        ay = hot_ok and (abs(err_y) <= cfg["tol_y_px"])
        # Estimate approximate stereo range from raw horizontal disparity (f*B ≈ 97.75 px*m) for height scaling
        disp_px = max(12.0, float(u1 - u2))
        est_range_m = max(0.8, min(4.0, 97.75 / disp_px))
        v = {
            "valid": hot_ok,
            "can_fire": can_fire,
            "temp_ts": min(float(s1.get("temp_ts") or 0.0), float(s2.get("temp_ts") or 0.0)),
            "stereo_matched": bool(res["stereo_matched"]),
            "dominant_cam": res["dominant"],
            "left_uv": [round(u1, 1), round(v1, 1)],
            "right_uv": [round(u2, 1), round(v2, 1)],
            "left_max_c": round(c1, 1),
            "right_max_c": round(c2, 1),
            "hot_avg_uv": [round(u_hot, 1), round(v_hot, 1)],
            "aim_offset_y_px": round(off_y, 1),
            "avg_uv": [round(u_aim, 1), round(v_aim, 1)],
            "est_range_m": round(est_range_m, 2),
            "err_x_px": round(err_x, 1),
            "err_y_px": round(err_y, 1),
            "err_yaw_deg": round(err_yaw_deg, 2),
            "err_pitch_deg": round(err_pitch_deg, 2),
            "aligned_x": ax,
            "aligned_y": ay,
            "aligned": ax and ay and can_fire,
        }
        with self._lock:
            self.vision = v
        return v

    def _fire_worker(self):
        """Triggers solenoid pulse, then transitions to persistent HOLDING posture (does NOT reset posture!)."""
        ok, msg = self.solenoid.trigger_pulse(abort_event=self._abort_evt)
        with self._lock:
            if self._abort_evt.is_set():
                return
            self.fired_once = True
            self.last_fire_note = msg
            if ok:
                self.state = "HOLDING"
                self.status_msg = f"🔒 已激发电磁开关！持续保持灭火姿态中（再次点击「停止灭火」恢复原姿态）"
            else:
                self.state = "HOLDING"
                self.status_msg = f"⚠️ 电磁开关异常({msg})，继续保持对准姿态（点击停止恢复）"

    def _check_gos_resp(self, resp: Optional[dict], dryrun: bool) -> bool:
        if dryrun:
            return True
        if resp is None:
            self.abort("无法连接 GOS 对准桥接服务 (10.21.31.104:9110)")
            return False
        blk = resp.get("block_reason") or ""
        if blk:
            if blk == "hes_estop":
                self.abort("机器狗实体急停已触发")
            else:
                self.abort(f"机器狗未处于站立 RL(17) 控制状态 ({blk})，请切至导航模式 + RL(17)")
            return False
        return True

    @staticmethod
    def _pitch_ff(pitch_deg: float) -> float:
        """Hardware-calibrated M20 Pro 0xF001 active hold shelf.
        M20 0xF001 treats |pitch_cmd| < ~0.22 as stick-released and relaxes to 0 deg after ~2s,
        while [0.25..0.35] keeps the pitch frozen rock-solid without drifting or moving further."""
        p = float(pitch_deg)
        if abs(p) < 0.6:
            return 0.0
        mag = min(0.36, 0.25 + 0.008 * abs(p))
        return -math.copysign(mag, p)

    def _compute_smooth_imu_hold(self, cur_p: float, cur_y: float, dt: float, frozen: bool = False) -> Tuple[float, float]:
        """Statue-still feedforward hold for Pitch + gentle crouched Yaw hold (|yaw| <= 0.14) in 0xF001.
        When frozen=True (LOCKING/HOLDING), outputs 100% strictly constant commands so robot NEVER moves again."""
        if not self._in_pose_mode:
            return 0.0, 0.0
        y_hold = max(-0.14, min(0.14, float(self._yaw_hold_cmd)))
        if frozen:
            if not self._pitch_used or self._hold_imu_p is None:
                return y_hold, 0.0
            if self._locked_p_cmd is None:
                self._locked_p_cmd = self._pitch_ff(self._hold_imu_p)
            return y_hold, self._locked_p_cmd

        p_hold = 0.0
        if self._hold_imu_p is not None:
            dp = cur_p - self._hold_imu_p  # >0 means nose too low -> need +pitch to lift UP
            ff_p = self._pitch_ff(self._hold_imu_p)
            if abs(dp) > 0.65:
                self._hold_p_bias = max(-0.12, min(0.12, self._hold_p_bias + 0.025 * dp * dt))
                p_raw = ff_p + self._hold_p_bias + 0.020 * dp
            else:
                p_raw = ff_p + self._hold_p_bias
            # Never kick opposite sign when holding a tilted pose (let natural spring gently settle)
            if self._hold_imu_p < -1.5 and dp > -2.5:
                p_raw = max(0.0, p_raw)
            elif self._hold_imu_p > 1.5 and dp < 2.5:
                p_raw = min(0.0, p_raw)
            p_hold = max(-0.45, min(0.45, p_raw))
        return y_hold, p_hold

    def _loop(self):
        while not self._stop_evt.is_set():
            now_m = time.monotonic()
            dt = max(0.02, min(0.25, now_m - self._last_tick_mono))
            self._last_tick_mono = now_m

            v = self._update_vision()
            with self._lock:
                st = self.state
                cfg = dict(self.cfg)

            if st in ("IDLE", "ABORTED", "ERROR"):
                if (now_m - self._last_ping_mono) >= 1.0:
                    self._last_ping_mono = now_m
                    self._send_gos({"cmd": "ping"})
                self._stop_evt.wait(0.10)
                continue

            if self._abort_evt.is_set():
                self._send_gos({"cmd": "stop"})
                self._stop_evt.wait(0.08)
                continue

            dry_tag = "[模拟空跑] " if cfg["dryrun"] else ""

            # =====================================================================
            # FIRING / PERSISTENT HOLDING: keep aimed 0xF001 posture indefinitely
            # until the user clicks "停止灭火" to restore original posture!
            # =====================================================================
            if st in ("FIRING", "HOLDING"):
                imu_rpy = (self.gos_telem or {}).get("imu_rpy_deg", [0.0, 0.0, 0.0])
                cur_p, cur_y = float(imu_rpy[1]), float(imu_rpy[2])
                # Strictly frozen hold in FIRING / HOLDING: NO live visual re-tracking, NO small-error jitter!
                y_hold, p_hold = self._compute_smooth_imu_hold(cur_p, cur_y, dt, frozen=True)

                with self._lock:
                    self.yaw_cmd = y_hold
                    self.pitch_cmd = p_hold
                    z_hold = self.z_cmd if self._in_pose_mode else 0.0
                    cur_h = (self.gos_telem or {}).get("height_m")
                    h_txt = f"站高={cur_h:.2f}m" if cur_h is not None else f"Z={z_hold:+.2f}"
                    if st == "HOLDING":
                        ex_s = f"{v['err_x_px']:+.0f}" if v["err_x_px"] is not None else "--"
                        ey_s = f"{v['err_y_px']:+.0f}" if v["err_y_px"] is not None else "--"
                        mode_tag = "调站高水平锁(零Pitch)" if (self._in_pose_mode and not self._pitch_used) else ("0xF001 站高+俯仰锁" if self._in_pose_mode else "导航原站姿")
                        if self.auto_fire:
                            self.status_msg = (
                                f"🔒 {dry_tag}灭火姿态保持中 [{mode_tag}]（Δx={ex_s}, Δy={ey_s}px | {h_txt} Pitch={cur_p:+.1f}°）— 再点停止恢复"
                            )
                        else:
                            self.status_msg = (
                                f"🎯 {dry_tag}火源已锁定保持中 [{mode_tag}]（Δx={ex_s}, Δy={ey_s}px | {h_txt} Pitch={cur_p:+.1f}°）— 可点「🔥 一键灭火」"
                            )

                hold_ch = "steer_dual" if self._in_pose_mode else "nav_plus_steer"
                resp = self._send_gos({
                    "cmd": "aim", "yaw": y_hold, "pitch": p_hold, "z": z_hold,
                    "channel": hold_ch, "dryrun": cfg["dryrun"],
                })
                if not self._check_gos_resp(resp, cfg["dryrun"]):
                    continue
                self._stop_evt.wait(0.06)
                continue

            # Initial aiming timeout safety (does NOT apply once FIRING/HOLDING!)
            if (now_m - self.aim_started_ts) > cfg["aim_timeout_sec"]:
                self.abort(f"对准超时（>{cfg['aim_timeout_sec']:.0f}s）")
                continue

            if not v["valid"]:
                if self.lost_since_mono == 0.0:
                    self.lost_since_mono = now_m
                self.lock_since_mono = 0.0
                with self._lock:
                    self.status_msg = f"⚠️ 火源信号低于 {cfg['min_fire_temp_c']:.0f}°C，保持当前站高等待重捕..."
                if (now_m - self.lost_since_mono) > 3.5:
                    self.abort("连续 3.5s 未检测到高温火源")
                    continue
                if self._in_pose_mode:
                    imu_rpy = (self.gos_telem or {}).get("imu_rpy_deg", [0.0, 0.0, 0.0])
                    y_h, p_h = self._compute_smooth_imu_hold(float(imu_rpy[1]), float(imu_rpy[2]), dt, frozen=True)
                    self.yaw_cmd = y_h
                    self.pitch_cmd = p_h
                    self._send_gos({"cmd": "aim", "yaw": y_h, "pitch": p_h, "z": self.z_cmd, "channel": "steer_dual", "dryrun": cfg["dryrun"]})
                else:
                    self.yaw_cmd = 0.0
                    self.pitch_cmd = 0.0
                    self._send_gos({"cmd": "aim", "yaw": 0.0, "pitch": 0.0, "z": 0.0, "channel": "nav_plus_steer", "dryrun": cfg["dryrun"]})
                self._stop_evt.wait(0.06)
                continue

            self.lost_since_mono = 0.0
            err_x = float(v["err_x_px"])
            err_y = float(v["err_y_px"])
            err_yaw_deg = float(v["err_yaw_deg"])
            err_pitch_deg = float(v["err_pitch_deg"])
            tol_x = float(cfg["tol_x_px"])
            tol_y = float(cfg["tol_y_px"])

            # =====================================================================
            # STAGE 1: SMOOTH YAW ALIGNMENT IN EXACT NAVIGATION GAIT (NO GAIT SWITCH!)
            # Uses /NAV_CMD.yaw_vel (rad/s) for silky-smooth, zero-overshoot turn in ~1-2s!
            # =====================================================================
            if st in ("ALIGN_YAW", "COARSE_YAW"):
                resp = self._send_gos({"cmd": "ping"}) if self._coarse_yaw_target is None else None
                cur_gait = (resp or self.gos_telem).get("gait")
                if (not cfg["dryrun"]) and cur_gait == GAIT_POSE_PITCH:
                    if (now_m - self.last_gait_req_mono) >= 0.8:
                        self.last_gait_req_mono = now_m
                        self._send_gos({"cmd": "set_gait", "gait": GAIT_WALK_BASIC, "dryrun": False})
                    self._stop_evt.wait(0.08)
                    continue

                if now_m < self._coarse_settle_until:
                    self._send_gos({"cmd": "aim", "yaw": 0.0, "pitch": 0.0, "channel": "nav_plus_steer", "dryrun": cfg["dryrun"]})
                    self._stop_evt.wait(0.05)
                    continue

                # Wait for a fresh post-stop stereo thermal frame so we NEVER act on stale pixels!
                if self._coarse_yaw_target is None and self._need_frame_after_ts > 0.0:
                    if float(v.get("temp_ts") or 0.0) <= self._need_frame_after_ts:
                        if self._frame_wait_started == 0.0:
                            self._frame_wait_started = now_m
                        if (now_m - self._frame_wait_started) < 2.8:
                            self._send_gos({"cmd": "aim", "yaw": 0.0, "pitch": 0.0, "channel": "nav_plus_steer", "dryrun": cfg["dryrun"]})
                            self._stop_evt.wait(0.05)
                            continue
                    self._need_frame_after_ts = 0.0
                    self._frame_wait_started = 0.0

                imu_rpy = (resp or self.gos_telem).get("imu_rpy_deg", [0.0, 0.0, 0.0])
                imu_p = float(imu_rpy[1])
                imu_yaw = float(imu_rpy[2])

                if self._coarse_yaw_target is None:
                    # Pure zero-offset Yaw alignment straight to err_x = 0 (NO pre-squat compensation!)
                    eff_err_x = err_x
                    eff_yaw_deg = err_yaw_deg
                    yaw_tight = min(tol_x, 8.0)
                    yaw_done = (abs(eff_err_x) <= yaw_tight) or (
                        self._yaw_trim_count >= 4 and abs(eff_err_x) <= min(tol_x, 12.0)
                    ) or (
                        self._yaw_trim_count >= 6 and abs(eff_err_x) <= max(tol_x, 16.0)
                    ) or (
                        (now_m - self._yaw_stage_started) >= 7.5 and abs(eff_err_x) <= max(tol_x, 18.0)
                    )
                    if yaw_done:
                        # If already vertically AND horizontally inside tolerance (no squat needed!), stay in nav gait!
                        if abs(err_x) <= tol_x and abs(err_y) <= tol_y:
                            self._in_pose_mode = False
                            self._hold_imu_p = None
                            self._hold_imu_y = imu_yaw
                            self._locked_p_cmd = 0.0
                            self.lock_since_mono = now_m
                            with self._lock:
                                self.yaw_cmd = 0.0
                                self.pitch_cmd = 0.0
                                self.state = "LOCKING"
                                self.status_msg = f"🔒 双轴已在容差内 (Δx={err_x:+.0f}, Δy={err_y:+.0f}px)，保持原导航站姿锁定中..."
                            continue
                        with self._lock:
                            self.yaw_cmd = 0.0
                            self.pitch_cmd = 0.0
                            self.state = "SWITCH_POSE_GAIT"
                            self.gait_switch_started_mono = now_m
                            self.gait_settled_mono = 0.0
                            self.last_gait_req_mono = 0.0
                            self.status_msg = f"🎯 步骤 1/5 Yaw 精准对齐完成 (Δx={err_x:+.0f}px)，切入 0xF001 执行一次性站高映射..."
                        continue

                    sgn_dir = -1.0 if cfg["invert_yaw"] else 1.0
                    self._coarse_yaw_target = _wrap_deg(imu_yaw - sgn_dir * eff_yaw_deg)
                    self._coarse_move_started = now_m
                    self._yaw_trim_count += 1

                rem_deg = _wrap_deg(self._coarse_yaw_target - imu_yaw)
                is_basic = (cur_gait == GAIT_WALK_BASIC)
                stop_deg = 0.65 if is_basic else 0.45
                # Stop early to prevent 0x1001 momentum overshoot, then wait for a guaranteed fresh thermal frame!
                if abs(rem_deg) <= stop_deg or (now_m - self._coarse_move_started) > 2.0 or cfg["dryrun"]:
                    self._coarse_yaw_target = None
                    self._coarse_settle_until = now_m + 0.45
                    self._need_frame_after_ts = time.time() + 0.35
                    self._frame_wait_started = 0.0
                    yaw_cmd = 0.0
                else:
                    # Adaptive deadzone for BOTH 0x1001 (~0.34 rad/s, capped at 0.38 to avoid overshoot) and 0x3003 (~0.28 rad/s)
                    max_vel = (0.38 if abs(rem_deg) < 6.0 else 0.42) if is_basic else max(0.32, min(0.42, float(cfg["max_yaw"])))
                    base_min = (0.34 if abs(rem_deg) > 1.2 else 0.31) if is_basic else (0.29 if abs(rem_deg) > 1.2 else 0.25)
                    stall_boost = min(0.08, max(0.0, (now_m - self._coarse_move_started - 0.35) * 0.10))
                    spd = min(max_vel, max(base_min + stall_boost, abs(rem_deg) * 0.075 * float(cfg["kp_yaw"])))
                    yaw_cmd = math.copysign(spd, rem_deg)

                with self._lock:
                    self.state = "ALIGN_YAW"
                    self.yaw_cmd = yaw_cmd
                    self.pitch_cmd = 0.0
                    self.status_msg = f"🎯 {dry_tag}步骤 1/5 Yaw 精准对齐：剩 {rem_deg:+.1f}° (Δx={err_x:+.0f}px) → ω={yaw_cmd:+.2f} rad/s"
                resp2 = self._send_gos({"cmd": "aim", "yaw": yaw_cmd, "pitch": 0.0, "channel": "nav_plus_steer", "dryrun": cfg["dryrun"]})
                if not self._check_gos_resp(resp2, cfg["dryrun"]):
                    continue
                self._stop_evt.wait(0.05)
                continue

            # =====================================================================
            # STAGE 2A: SINGLE CLEAN SWITCH TO 0xF001 (ONLY WHEN PITCH TILT NEEDED)
            # =====================================================================
            if st == "SWITCH_POSE_GAIT":
                if cfg["dryrun"]:
                    self._in_pose_mode = True
                    with self._lock:
                        self.state = "ALIGN_PITCH"
                    continue
                resp = self._send_gos({"cmd": "aim", "yaw": 0.0, "pitch": 0.0, "channel": "steer_dual", "dryrun": False})
                if not self._check_gos_resp(resp, False):
                    continue
                cur_gait = (resp or {}).get("gait")
                if cur_gait == GAIT_POSE_PITCH:
                    if self.gait_settled_mono == 0.0:
                        self.gait_settled_mono = now_m + 0.80
                    if now_m >= self.gait_settled_mono:
                        self._in_pose_mode = True
                        self._pose_pitch_target = None
                        self._pose_yaw_target = None
                        self._pose_settle_until = 0.0
                        self._pose_pitch_stuck_since = 0.0
                        self._pose_yaw_stuck_since = 0.0
                        self._pose_pitch_int = 0.0
                        self._hold_p_bias = 0.0
                        self._hold_imu_p = None
                        self._locked_p_cmd = None
                        self._yaw_hold_cmd = 0.0
                        # Height is strictly one-shot per locate run: never re-adjust if already completed!
                        if not self._height_done:
                            self.z_cmd = 0.0
                            self._yaw_fine_done = False  # Step 3: gentle crouched Yaw micro-trim (safe ±0.24 cap)
                            self._yaw_fine_steps = 0
                            self._yaw_fine_started = 0.0
                        self._pitch_used = False
                        # Force a brand-new thermal frame AFTER 0xF001 neutral height has settled!
                        self._need_frame_after_ts = time.time()
                        self._frame_wait_started = 0.0
                        with self._lock:
                            self.state = "ALIGN_HEIGHT" if not self._height_done else "ALIGN_PITCH"
                            self.status_msg = "⬇️ 步骤 2/5：等待站姿稳定与新鲜热图，执行一次性站高映射..." if not self._height_done else "🎯 恢复 0xF001（保持已锁定站高）..."
                        continue
                else:
                    if (now_m - self.last_gait_req_mono) >= 0.7:
                        self.last_gait_req_mono = now_m
                        self._send_gos({"cmd": "set_gait", "gait": GAIT_POSE_PITCH, "dryrun": False})
                    if (now_m - self.gait_switch_started_mono) >= 3.5:
                        self.abort(f"无法切入 0xF001 俯仰模式（当前被锁定在 0x{int(cur_gait or 0):X}）")
                        continue
                self._stop_evt.wait(0.06)
                continue

            # =====================================================================
            # STAGE 2B: STABLE PITCH-ONLY LOCK (YAW=0 ALWAYS IN 0xF001 -> ZERO BOUNCE!)
            # Also handles LOCKING directly in navigation gait if Pitch needed no tilt!
            # =====================================================================
            cur_gait = (self.gos_telem or {}).get("gait")
            if self._in_pose_mode and (not cfg["dryrun"]) and cur_gait != GAIT_POSE_PITCH:
                with self._lock:
                    self.state = "SWITCH_POSE_GAIT"
                    self.gait_switch_started_mono = now_m
                    self.gait_settled_mono = 0.0
                    self.last_gait_req_mono = 0.0
                    self._pose_pitch_target = None
                    self.yaw_cmd = 0.0
                    self.pitch_cmd = 0.0
                    self.status_msg = f"🔄 检测到步态变回 0x{int(cur_gait or 0):X}，重新切入 0xF001..."
                self._send_gos({"cmd": "aim", "yaw": 0.0, "pitch": 0.0, "channel": "steer_dual", "dryrun": False})
                self._stop_evt.wait(0.08)
                continue

            imu_rpy = (self.gos_telem or {}).get("imu_rpy_deg", [0.0, 0.0, 0.0])
            imu_p = float(imu_rpy[1])
            imu_y = float(imu_rpy[2])

            # Stationary settle wait after Height/Yaw/Pitch step -> hold ALL 3 axes smoothly!
            if now_m < self._pose_settle_until:
                y_h, p_h = self._compute_smooth_imu_hold(imu_p, imu_y, dt)
                z_h = self.z_cmd if self._in_pose_mode else 0.0
                ch_now = "steer_dual" if self._in_pose_mode else "nav_plus_steer"
                resp = self._send_gos({"cmd": "aim", "yaw": y_h, "pitch": p_h, "z": z_h, "channel": ch_now, "dryrun": cfg["dryrun"]})
                if not self._check_gos_resp(resp, cfg["dryrun"]):
                    continue
                cur_h = (resp or self.gos_telem or {}).get("height_m")
                h_s = f"站高={cur_h:.2f}m" if cur_h is not None else f"Z={z_h:+.2f}"
                with self._lock:
                    self.yaw_cmd = y_h
                    self.pitch_cmd = p_h
                    self.status_msg = f"🎯 {dry_tag}稳态核对偏差 (Δx={err_x:+.0f}, Δy={err_y:+.0f}px | {h_s} Pitch={imu_p:+.1f}°)..."
                self._stop_evt.wait(0.06)
                continue

            # Fresh thermal frame gate: NEVER make a new Height/Yaw/Pitch decision on a stale/frozen frame!
            if (self._pose_pitch_target is None) and self._need_frame_after_ts > 0.0:
                if float(v.get("temp_ts") or 0.0) <= self._need_frame_after_ts:
                    if self._frame_wait_started == 0.0:
                        self._frame_wait_started = now_m
                    if (now_m - self._frame_wait_started) < 3.2:
                        y_h, p_h = self._compute_smooth_imu_hold(imu_p, imu_y, dt)
                        z_h = self.z_cmd if self._in_pose_mode else 0.0
                        ch_now = "steer_dual" if self._in_pose_mode else "nav_plus_steer"
                        resp = self._send_gos({"cmd": "aim", "yaw": y_h, "pitch": p_h, "z": z_h, "channel": ch_now, "dryrun": cfg["dryrun"]})
                        if not self._check_gos_resp(resp, cfg["dryrun"]):
                            continue
                        with self._lock:
                            self.yaw_cmd = y_h
                            self.pitch_cmd = p_h
                            self.status_msg = f"⏳ {dry_tag}等待双目红外刷新最新帧后再微调 (已等 {now_m - self._frame_wait_started:.1f}s)..."
                        self._stop_evt.wait(0.06)
                        continue
                self._need_frame_after_ts = 0.0
                self._frame_wait_started = 0.0

            moving_p = (self._pose_pitch_target is not None)

            if not moving_p:
                if abs(imu_p) < 10.0:
                    self._pose_pitch_stuck_since = 0.0

                # =====================================================================
                # STEP 2/5: ONE-SHOT RELATIVE HEIGHT MAPPING (dh_mm = err_y * k, Pitch=0, Yaw=0!)
                # Runs STRICTLY ONCE after 0xF001 neutral settles; z_cmd is locked immutably thereafter!
                # =====================================================================
                if self._in_pose_mode and (not self._height_done):
                    self._height_done = True
                    if err_y > tol_y:
                        # Prefer true stereo-calibrated range Z if fresh (<2.5s), else conservative disparity estimate.
                        # Calibrated focal length f_y = 836.1 px -> ideal k = 1000*D/836.1 mm/px; apply 0.72 conservative
                        # damping (k in [0.60, 1.50] mm/px) and cap max squat z in [-0.48, 0.0] so it NEVER over-squats!
                        cal_r = self.calibrated_range_m if (self.calibrated_range_m and (time.time() - self.calibrated_range_ts) < 2.5) else None
                        est_r = float(cal_r if cal_r is not None else (v.get("est_range_m") or 1.40))
                        k_mm_per_px = max(0.60, min(1.50, 0.72 * est_r / 0.8361))
                        dh_mm = err_y * k_mm_per_px
                        new_z = max(-0.48, min(0.0, -(dh_mm / 255.0)))
                        self.z_cmd = round(new_z, 3)
                        self._hold_imu_p = None
                        self._locked_p_cmd = None
                        settle_s = min(1.65, max(0.95, abs(new_z) / 0.70 + 0.80))
                        self._pose_settle_until = now_m + settle_s
                        self._need_frame_after_ts = time.time() + settle_s - 0.10
                        self._frame_wait_started = 0.0
                        with self._lock:
                            self.state = "ALIGN_HEIGHT"
                            self.yaw_cmd = 0.0
                            self.pitch_cmd = 0.0
                            self.status_msg = (
                                f"⬇️ {dry_tag}步骤 2/5 一次性站高映射：Δy={err_y:+.0f}px × {k_mm_per_px:.2f}mm/px "
                                f"= -{dh_mm:.0f}mm → Z={self.z_cmd:+.2f} (上限-0.48，仅调一次)"
                            )
                        resp = self._send_gos({
                            "cmd": "aim", "yaw": 0.0, "pitch": 0.0, "z": self.z_cmd,
                            "channel": "steer_dual", "dryrun": cfg["dryrun"],
                        })
                        if not self._check_gos_resp(resp, cfg["dryrun"]):
                            continue
                        self._stop_evt.wait(0.05)
                        continue

                # =====================================================================
                # STEP 3/5: GENTLE CROUCHED YAW MICRO-TRIM (CALIBRATED ~27 deg/unit, SAFE ±0.14 CAP!)
                # Runs AFTER height settles, keeping z_cmd strictly locked and Pitch=0!
                # =====================================================================
                if self._in_pose_mode and (not self._yaw_fine_done):
                    if self._yaw_fine_started == 0.0:
                        self._yaw_fine_started = now_m
                    yaw_fine_tol = min(tol_x, 12.0)
                    yaw_timed_out = (self._yaw_fine_steps >= 3) or ((now_m - self._yaw_fine_started) >= 3.5)
                    if abs(err_x) <= yaw_fine_tol or yaw_timed_out:
                        self._yaw_fine_done = True
                    else:
                        # Hardware-calibrated 0xF001 Steer.yaw gain ≈ 27 deg/unit -> divide by 26.0, cap ±0.14 (never collapses Pitch!)
                        sgn_y = -1.0 if cfg["invert_yaw"] else 1.0
                        delta_y_cmd = max(-0.055, min(0.055, sgn_y * (err_yaw_deg / 26.0)))
                        new_y_hold = max(-0.14, min(0.14, self._yaw_hold_cmd + delta_y_cmd))
                        if abs(new_y_hold - self._yaw_hold_cmd) < 0.008:
                            self._yaw_fine_done = True
                        else:
                            self._yaw_hold_cmd = round(new_y_hold, 3)
                            self._yaw_fine_steps += 1
                            self._pose_settle_until = now_m + 0.65
                            self._need_frame_after_ts = time.time() + 0.55
                            self._frame_wait_started = 0.0
                            with self._lock:
                                self.state = "ALIGN_YAW_FINE"
                                self.yaw_cmd = self._yaw_hold_cmd
                                self.pitch_cmd = 0.0
                                self.status_msg = (
                                    f"🎯 {dry_tag}步骤 3/5 精调 Yaw #{self._yaw_fine_steps}/3 (锁定 Z={self.z_cmd:+.2f})："
                                    f"Δx={err_x:+.0f}px ({err_yaw_deg:+.1f}°) → Yaw={self._yaw_hold_cmd:+.3f}"
                                )
                            resp = self._send_gos({
                                "cmd": "aim", "yaw": self._yaw_hold_cmd, "pitch": 0.0, "z": self.z_cmd,
                                "channel": "steer_dual", "dryrun": cfg["dryrun"],
                            })
                            if not self._check_gos_resp(resp, cfg["dryrun"]):
                                continue
                            self._stop_evt.wait(0.05)
                            continue

                # =====================================================================
                # STEP 4/5 & 5/5: SLOW PITCH MICRO-TRIM -> ABSOLUTE FROZEN LOCK!
                # Once LOCKING starts, NEVER jump back out to ALIGN_PITCH on flame flicker!
                # =====================================================================
                need_p = (abs(err_y) > tol_y) and (self.lock_since_mono == 0.0)
                pitch_limit = (abs(imu_p) >= 10.0) and (self._pose_pitch_stuck_since > 0) and ((now_m - self._pose_pitch_stuck_since) >= 0.6)

                if (not need_p) or (cfg["allow_pitch_sat_fire"] and pitch_limit):
                    if self.lock_since_mono == 0.0:
                        self.lock_since_mono = now_m
                        self._hold_imu_p = imu_p if self._pitch_used else None
                        self._hold_imu_y = imu_y
                        self._locked_p_cmd = self._pitch_ff(imu_p) if self._pitch_used else 0.0
                        self._hold_drift_since = 0.0
                    held = now_m - self.lock_since_mono
                    y_h, p_h = self._compute_smooth_imu_hold(imu_p, imu_y, dt, frozen=True)
                    z_h = self.z_cmd if self._in_pose_mode else 0.0
                    ch_now = "steer_dual" if self._in_pose_mode else "nav_plus_steer"
                    resp = self._send_gos({"cmd": "aim", "yaw": y_h, "pitch": p_h, "z": z_h, "channel": ch_now, "dryrun": cfg["dryrun"]})
                    if not self._check_gos_resp(resp, cfg["dryrun"]):
                        continue
                    cur_h = (resp or self.gos_telem or {}).get("height_m")
                    h_s = f"站高={cur_h:.2f}m" if cur_h is not None else f"Z={z_h:+.2f}"
                    # Keep lock confirmation crisp (at most 1.0s for locate-only mode, full lock_hold_sec for auto_fire)
                    req_lock_s = float(cfg["lock_hold_sec"]) if self.auto_fire else min(1.0, float(cfg["lock_hold_sec"]))
                    if held >= req_lock_s:
                        c_l = float(v.get("left_max_c") or 0.0)
                        c_r = float(v.get("right_max_c") or 0.0)
                        if self.auto_fire and ((not v.get("can_fire", False)) or c_l < cfg["min_fire_temp_c"] or c_r < cfg["min_fire_temp_c"]):
                            self.lock_since_mono = 0.0
                            with self._lock:
                                self.state = "ALIGN_PITCH" if self._in_pose_mode else "ALIGN_YAW"
                                self.status_msg = f"⚠️ 需双目同锁高温目标且≥{cfg['min_fire_temp_c']:.0f}°C（左 {c_l:.1f}°C / 右 {c_r:.1f}°C）"
                        elif not self.auto_fire:
                            with self._lock:
                                self.state = "HOLDING"
                                self.yaw_cmd = y_h
                                self.pitch_cmd = p_h
                                self.status_msg = f"🔒 步骤 5/5 已彻底锁死静止（Δx={err_x:+.0f}, Δy={err_y:+.0f}px | {h_s} Pitch={imu_p:+.1f}°）— 解除瞄准前绝不再动"
                        else:
                            with self._lock:
                                self.state = "FIRING"
                                self.yaw_cmd = y_h
                                self.pitch_cmd = p_h
                                self.status_msg = f"⚡ 五步精准锁定最高温目标（Δx={err_x:+.0f}, Δy={err_y:+.0f}px，≥{cfg['min_fire_temp_c']:.0f}°C）！激发电磁阀..."
                            threading.Thread(target=self._fire_worker, daemon=True).start()
                    else:
                        with self._lock:
                            self.state = "LOCKING"
                            self.yaw_cmd = y_h
                            self.pitch_cmd = p_h
                            self.status_msg = f"🔒 {dry_tag}步骤 5/5 静止锁死确认中 (Δx={err_x:+.0f}, Δy={err_y:+.0f}px | {h_s} Pitch={imu_p:+.1f}°)，{held:.1f}/{req_lock_s:.1f}s..."
                    self._stop_evt.wait(0.06)
                    continue

                if not self._in_pose_mode:
                    self.lock_since_mono = 0.0
                    with self._lock:
                        self.state = "SWITCH_POSE_GAIT"
                        self.gait_switch_started_mono = now_m
                        self.gait_settled_mono = 0.0
                        self.last_gait_req_mono = 0.0
                        self.status_msg = f"🎯 目标垂直偏移 (Δy={err_y:+.0f}px)，切入 0xF001 执行站高映射..."
                    continue

                # STEP 4/5 SLOW PITCH MICRO-TRIM (clamped to max ±3.0 deg per gentle step!)
                self.lock_since_mono = 0.0
                self._locked_p_cmd = None
                self._pitch_used = True
                sgn_p = -1.0 if cfg["invert_pitch"] else 1.0
                step_p_deg = max(-3.0, min(3.0, sgn_p * err_pitch_deg))
                tgt_p = max(-12.0, min(10.0, imu_p + step_p_deg))
                self._pose_pitch_target = tgt_p
                self._pose_pitch_int = 0.0
                self._pose_last_imu_p = imu_p
                self._pose_move_started = now_m
                moving_p = True

            # Execute gentle 50ms IMU inner loop for Pitch ONLY (keep z_cmd & safe _yaw_hold_cmd steady!)
            pitch_cmd = 0.0
            max_p = min(0.44, max(0.38, float(cfg["max_pitch"])))
            p_done = True

            if self._pose_pitch_target is not None:
                rem_p_deg = imu_p - self._pose_pitch_target  # >0: nose too low -> need +pitch; <0: nose too high -> need -pitch
                if abs(rem_p_deg) <= 0.45 or cfg["dryrun"]:
                    self._hold_imu_p = self._pose_pitch_target
                    self._pose_pitch_target = None
                    _, pitch_cmd = self._compute_smooth_imu_hold(imu_p, imu_y, dt)
                else:
                    p_done = False
                    if (now_m - self._pose_move_started) > 1.5 and self._pose_last_imu_p is not None:
                        if abs(imu_p - self._pose_last_imu_p) < 0.25:
                            if abs(imu_p) >= 10.0 and self._pose_pitch_stuck_since == 0.0:
                                self._pose_pitch_stuck_since = now_m
                            self._hold_imu_p = imu_p
                            self._pose_pitch_target = None
                            p_done = True
                            _, pitch_cmd = self._compute_smooth_imu_hold(imu_p, imu_y, dt)
                        else:
                            self._pose_last_imu_p = imu_p
                            self._pose_pitch_stuck_since = 0.0
                    if not p_done:
                        # Gentle breakaway drive (capped 0.37..0.44 + bridge 0.85/s slew -> slow, zero slamming!)
                        ff_p = self._pitch_ff(self._pose_pitch_target)
                        self._pose_pitch_int = max(-0.05, min(0.05, self._pose_pitch_int + cfg["ki_pitch"] * (rem_p_deg / 18.0) * dt))
                        same_sign_as_ff = (rem_p_deg * ff_p) > 0.0
                        base_break = max(0.37, abs(ff_p) + 0.05) if same_sign_as_ff else 0.37
                        mag = min(max_p, base_break + 0.012 * abs(rem_p_deg) * min(1.0, float(cfg["kp_pitch"])) + abs(self._pose_pitch_int))
                        pitch_cmd = math.copysign(mag, rem_p_deg)

            if p_done or (now_m - self._pose_move_started) > 2.4:
                self._hold_imu_p = self._hold_imu_p if self._hold_imu_p is not None else imu_p
                self._pose_pitch_target = None
                self._pose_settle_until = now_m + 0.65
                self._need_frame_after_ts = time.time() + 0.55
                self._frame_wait_started = 0.0
                _, pitch_cmd = self._compute_smooth_imu_hold(imu_p, imu_y, dt)

            with self._lock:
                self.state = "ALIGN_PITCH"
                self.yaw_cmd = self._yaw_hold_cmd
                self.pitch_cmd = pitch_cmd
                self.status_msg = (
                    f"🎯 {dry_tag}步骤 4/5 缓慢调 Pitch (保持 Z={self.z_cmd:+.2f} Yaw={self._yaw_hold_cmd:+.2f})："
                    f"Δ=({err_x:+.0f},{err_y:+.0f})px → Pitch={pitch_cmd:+.2f} | IMU={imu_p:+.1f}°"
                )

            resp = self._send_gos({
                "cmd": "aim", "yaw": self._yaw_hold_cmd, "pitch": pitch_cmd, "z": self.z_cmd,
                "channel": "steer_dual", "dryrun": cfg["dryrun"],
            })
            if not self._check_gos_resp(resp, cfg["dryrun"]):
                continue
            self._stop_evt.wait(0.05)

    def render_aim_frame(self, colormap_name: str = "inferno") -> np.ndarray:
        s1 = self.cams["cam1"].snapshot_raw()
        s2 = self.cams["cam2"].snapshot_raw()
        with self._lock:
            v = dict(self.vision)
            st = self.state
            cfg = dict(self.cfg)
            yaw_c = self.yaw_cmd
            pitch_c = self.pitch_cmd

        panels = []
        for idx, (cid, snap, role) in enumerate([("cam1", s1, "LEFT .212"), ("cam2", s2, "RIGHT .211")]):
            tm = snap.get("temp_map")
            if tm is not None:
                lo = float(np.percentile(tm, 2.0))
                hi = max(lo + 1.0, float(tm.max()))
                norm = np.clip((tm - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
                vis = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
            elif snap.get("rtsp_bgr") is not None:
                vis = snap["rtsp_bgr"].copy()
            else:
                vis = np.zeros((512, 640, 3), dtype=np.uint8)
            if vis.shape[:2] != (512, 640):
                vis = cv2.resize(vis, (640, 512))

            tx, ty = int(cfg["tol_x_px"]), int(cfg["tol_y_px"])
            box_col = (50, 235, 110) if v["aligned"] else (120, 170, 220)
            cv2.rectangle(vis, (320 - tx, 256 - ty), (320 + tx, 256 + ty), box_col, 1)
            cv2.line(vis, (320 - 18, 256), (320 + 18, 256), box_col, 1)
            cv2.line(vis, (320, 256 - 18), (320, 256 + 18), box_col, 1)

            uv = v["left_uv"] if idx == 0 else v["right_uv"]
            tc = v["left_max_c"] if idx == 0 else v["right_max_c"]
            if uv is not None:
                u, vy = int(round(uv[0])), int(round(uv[1]))
                # Highest-temp indicator: X marker (no box on hottest pixel)
                cv2.drawMarker(vis, (u, vy), (0, 230, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
                cv2.putText(vis, f"{tc:.1f}C", (min(560, u + 12), max(42, vy - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)

            if v["avg_uv"] is not None:
                au, av = int(round(v["avg_uv"][0])), int(round(v["avg_uv"][1]))
                acol = (50, 255, 120) if v["aligned"] else (40, 130, 255)
                # Aim target box placed 15px directly below hottest point
                cv2.rectangle(vis, (max(0, au - 14), max(0, av - 14)), (min(639, au + 14), min(511, av + 14)), acol, 2)
                cv2.circle(vis, (au, av), 2, acol, -1)

            cv2.rectangle(vis, (0, 0), (640, 28), (10, 16, 28), -1)
            hud = f"{role} | Max={tc:.1f}C" if tc is not None else f"{role} | Waiting..."
            if idx == 0 and v["err_x_px"] is not None:
                hud += f" | AvgErr=({v['err_x_px']:+.0f}, {v['err_y_px']:+.0f})px"
            elif idx == 1:
                hud += f" | {st} | Yaw={yaw_c:+.2f} Pitch={pitch_c:+.2f}"
            cv2.putText(vis, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (120, 255, 160) if v["aligned"] else (225, 235, 248), 1, cv2.LINE_AA)
            panels.append(vis)

        return np.hstack(panels)
