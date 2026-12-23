#!/usr/bin/env python3
"""Orin -> GOS (10.21.31.104) Long-Range Fire Pose (with Orientation) & Mission Handoff Bridge.

Aligned 100% with GOS Navigation (`m20_orin_fire_pose/v2` & `m20_gos_fire_status/v1`):
  1. Converts Orin stereo thermal 3D target (OpenCV camera frame: +X right, +Y down, +Z fwd)
     into ROS REP-103 `base_link` (+X fwd, +Y left, +Z up) with facing-fire orientation
     (`yaw` + `quat_xyzw`) AND pre-computed `1.2 m` extinguish standoff pose (`standoff_base`).
  2. Multi-frame temporal confirmation (default 3 consecutive stereo-matched frames within 0.85m)
     prevents single-frame noise from interrupting autonomous patrol.
  3. Publishes over redundant wired LAN channels (enP8p1s0 10.21.31.50 -> GOS 10.21.31.104):
       - UDP JSON -> 10.21.31.104:9100 (5 Hz stream when push_enabled or on manual send)
       - HTTP POST -> http://10.21.31.104:8088/api/fire/alert (on confirmed trigger / manual send)
       - UDP -> 10.21.31.104:9110 (`m20_aim_bridge.py` -> ROS 2 `/m20/fire_alert` + live `world` transform)
  4. Sends Extinguish-Done signal (`event: "extinguish_done"`) via HTTP `:8088/api/fire/extinguish_done`,
     UDP `:9100`, and ROS 2 `/m20/fire_extinguish_done` (`std_msgs/msg/Bool`) via `:9110`.
  5. Receives GOS arrival webhook (`POST /api/fire/gos_arrived`) and polls GOS fire status (`:8088/api/fire/status`).
"""
import json
import math
import socket
import threading
import time
import urllib.request
from typing import Optional


def _yaw_to_quat_xyzw(yaw_rad: float):
    half = 0.5 * float(yaw_rad)
    return [0.0, 0.0, round(math.sin(half), 5), round(math.cos(half), 5)]


class GosFireBridge:
    """Maintains GOS link health and dispatches fire poses (with orientation) & mission handoff over wired LAN."""

    def __init__(
        self,
        gos_ip: str = "10.21.31.104",
        gos_udp_port: int = 9100,
        gos_aim_port: int = 9110,
        gos_editor_port: int = 8088,
        gos_hub_port: int = 8090,
        push_enabled: bool = True,
        standoff_m: float = 1.2,
        cam_in_base_xyz=(0.18, 0.0, 0.25),
        confirm_frames: int = 3,
    ):
        self.gos_ip = gos_ip
        self.gos_udp_port = int(gos_udp_port)
        self.gos_aim_port = int(gos_aim_port)
        self.gos_editor_port = int(gos_editor_port)
        self.gos_hub_port = int(gos_hub_port)
        self.push_enabled = bool(push_enabled)
        self.standoff_m = float(standoff_m)
        self.cam_in_base_xyz = [float(v) for v in cam_in_base_xyz]
        self.confirm_frames = max(1, int(confirm_frames))

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._aim_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._aim_sock.settimeout(0.20)

        self._reachable = False
        self._hub_online = False
        self._editor_online = False
        self._rtt_ms = None
        self._last_check_ts = 0.0
        self._sent_count = 0
        self._http_sent_count = 0
        self._last_http_status = ""
        self._last_payload = None
        self._last_world_info = None
        self._last_world_info_ts = 0.0
        self._last_send_ts = 0.0
        self._last_http_alert_ts = 0.0

        # Temporal confirmation state (prevents false patrol interrupts from 1-frame noise)
        self._confirm_streak = 0
        self._last_xyz_base = None
        self._active_fire_id = ""
        self._confirmed_dispatched_id = ""

        # GOS -> Orin mission feedback
        self._gos_arrived = False
        self._gos_arrival_payload = None
        self._gos_mission_status = None
        self._extinguish_done_sent = False
        self._last_extinguish_done_ts = 0.0

        self._thread = threading.Thread(target=self._health_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _http_post_json(self, url: str, payload: dict, timeout: float = 0.8) -> tuple:
        try:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read(512).decode("utf-8", errors="replace")
                return True, f"HTTP {resp.status}", body
        except Exception as exc:
            return False, str(exc), ""

    def _http_get_json(self, url: str, timeout: float = 0.6) -> Optional[dict]:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                if resp.status == 200:
                    return json.loads(resp.read(8192).decode("utf-8", errors="replace"))
        except Exception:
            return None
        return None

    def _health_loop(self):
        while not self._stop.is_set():
            hub_ok = False
            editor_ok = False
            reach_ok = False
            rtt = None
            for port in (self.gos_editor_port, self.gos_hub_port, 22):
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(0.8)
                try:
                    t_try = time.monotonic()
                    s.connect((self.gos_ip, port))
                    if rtt is None:
                        rtt = round((time.monotonic() - t_try) * 1000.0, 2)
                    reach_ok = True
                    if port == self.gos_editor_port:
                        editor_ok = True
                    elif port == self.gos_hub_port:
                        hub_ok = True
                except OSError:
                    pass
                finally:
                    s.close()

            gos_fire_st = None
            if editor_ok:
                gos_fire_st = self._http_get_json(
                    f"http://{self.gos_ip}:{self.gos_editor_port}/api/fire/status", timeout=0.6
                )

            with self._lock:
                self._reachable = reach_ok
                self._hub_online = hub_ok
                self._editor_online = editor_ok
                self._rtt_ms = rtt
                self._last_check_ts = time.time()
                if isinstance(gos_fire_st, dict):
                    self._gos_mission_status = gos_fire_st
                    fm = gos_fire_st.get("fire_mission") if isinstance(gos_fire_st.get("fire_mission"), dict) else gos_fire_st
                    ms = str(fm.get("state") or "")
                    if ms == "ARRIVED_FIRE":
                        self._gos_arrived = True
                    elif ms in ("IDLE", "PATROL", "COARSE_LOCKING", "APPROACHING_FIRE", "REFOCUSING", "RETURNING", "RETURNED"):
                        self._gos_arrived = False
                        if ms in ("IDLE", "PATROL", "RETURNED"):
                            self._gos_arrival_payload = None
                            self._extinguish_done_sent = False

            self._stop.wait(2.5)

    def _compute_base_poses(self, stereo_xyz_m, standoff_m: Optional[float] = None):
        """Convert OpenCV camera midpoint (X_right, Y_down, Z_fwd) -> ROS REP-103 base_link fire + standoff poses."""
        x_cam, y_cam, z_cam = float(stereo_xyz_m[0]), float(stereo_xyz_m[1]), float(stereo_xyz_m[2])
        dx, dy, dz = self.cam_in_base_xyz
        fx = z_cam + dx
        fy = -x_cam + dy
        fz = -y_cam + dz
        d_xy = math.hypot(fx, fy)
        yaw = math.atan2(fy, fx) if d_xy > 1e-4 else 0.0
        quat = _yaw_to_quat_xyzw(yaw)

        st_dist = self.standoff_m if standoff_m is None else max(0.4, min(5.0, float(standoff_m)))
        if d_xy > st_dist:
            sx = fx - st_dist * math.cos(yaw)
            sy = fy - st_dist * math.sin(yaw)
        else:
            sx, sy = 0.0, 0.0

        fire_base = {
            "frame_id": "base_link",
            "x": round(fx, 3),
            "y": round(fy, 3),
            "z": round(fz, 3),
            "yaw": round(yaw, 4),
            "yaw_rad": round(yaw, 4),
            "yaw_deg": round(math.degrees(yaw), 2),
            "quat_xyzw": quat,
        }
        standoff_base = {
            "frame_id": "base_link",
            "x": round(sx, 3),
            "y": round(sy, 3),
            "z": 0.0,
            "yaw": round(yaw, 4),
            "yaw_rad": round(yaw, 4),
            "yaw_deg": round(math.degrees(yaw), 2),
            "quat_xyzw": quat,
        }
        return fire_base, standoff_base, round(math.sqrt(fx * fx + fy * fy + fz * fz), 3), st_dist

    def build_alert_payload(
        self,
        cam_summaries: dict,
        fire_thresh_c: float,
        stereo_xyz_m=None,
        primary_meta: Optional[dict] = None,
        frame_id: str = "base_link",
        force_confirm: bool = False,
    ) -> dict:
        """Build standardized `m20_orin_fire_pose/v2` payload with fire position, orientation, and 1.2m standoff."""
        now_ts = round(time.time(), 3)
        c1 = cam_summaries.get("cam1", {})
        c2 = cam_summaries.get("cam2", {})
        c1_max = c1.get("max_c")
        c2_max = c2.get("max_c")
        max_temp_c = max(float(c1_max or 0.0), float(c2_max or 0.0))

        fire_base = None
        standoff_base = None
        range_m = None
        st_dist = self.standoff_m
        confidence = 0.0
        epi_dy = None
        ncc_score = None
        detected = False
        confirmed = False

        if stereo_xyz_m is not None:
            fire_base, standoff_base, range_m, st_dist = self._compute_base_poses(stereo_xyz_m)
            if isinstance(primary_meta, dict):
                epi_dy = primary_meta.get("epipolar_dy_px")
                ncc_score = primary_meta.get("ncc_score")
                if primary_meta.get("temp_max_c") is not None:
                    max_temp_c = max(max_temp_c, float(primary_meta["temp_max_c"]))
            # Confidence score in [0.5, 0.99] combining NCC correlation and epipolar error
            if ncc_score is not None:
                confidence = max(0.4, min(0.99, float(ncc_score)))
            elif epi_dy is not None:
                confidence = max(0.5, min(0.95, 1.0 - min(0.5, float(epi_dy) / 16.0)))
            else:
                confidence = 0.85

            detected = (max_temp_c >= float(fire_thresh_c)) or force_confirm

        with self._lock:
            if detected and fire_base is not None:
                cur_pt = (fire_base["x"], fire_base["y"], fire_base["z"])
                if self._last_xyz_base is not None:
                    jump = math.sqrt(sum((a - b) ** 2 for a, b in zip(cur_pt, self._last_xyz_base)))
                    if jump <= 0.85:
                        self._confirm_streak += 1
                    else:
                        self._confirm_streak = 1
                else:
                    self._confirm_streak = 1
                self._last_xyz_base = cur_pt
                confirmed = force_confirm or (self._confirm_streak >= self.confirm_frames)
                if confirmed and not self._active_fire_id:
                    self._active_fire_id = f"fire_{int(now_ts)}"
            else:
                self._confirm_streak = 0
                self._last_xyz_base = None
                confirmed = False

            fire_id = self._active_fire_id or (f"fire_{int(now_ts)}" if detected else "")
            if isinstance(self._last_world_info, dict) and (now_ts - self._last_world_info_ts) < 2.0:
                world_info = dict(self._last_world_info)
            else:
                world_info = {}

        payload = {
            "schema": "m20_orin_fire_pose/v2",
            "event": "fire_detected" if detected else "no_fire",
            "fire_id": fire_id,
            "ts": now_ts,
            "timestamp": now_ts,
            "source": "orin_dual_thermal",
            "detected": bool(detected),
            "fire_detected": bool(detected),
            "confirmed": bool(confirmed),
            "confirm_frames": int(self._confirm_streak),
            "threshold_c": round(float(fire_thresh_c), 2),
            "max_temp_c": round(float(max_temp_c), 2),
            "left_max_c": c1_max,
            "right_max_c": c2_max,
            "range_m": range_m,
            "standoff_m": round(st_dist, 2),
            "confidence": round(confidence, 3),
            "epipolar_dy_px": epi_dy,
            "ncc_score": ncc_score,
            "frame": frame_id,
            "fire_base": fire_base,
            "standoff_base": standoff_base,
            "odom_valid": bool(world_info.get("odom_valid", False)),
            "fire_world": world_info.get("fire_world"),
            "standoff_world": world_info.get("standoff_world"),
            "robot_pose_world": world_info.get("robot_pose_world"),
            "stereo_target": {
                "valid": stereo_xyz_m is not None,
                "frame_id": frame_id,
                "xyz_m": [fire_base["x"], fire_base["y"], fire_base["z"]] if fire_base else None,
                "yaw_rad": fire_base["yaw_rad"] if fire_base else None,
            },
        }
        with self._lock:
            self._last_payload = payload
        return payload

    def _send_to_aim_bridge(self, req: dict) -> Optional[dict]:
        try:
            self._aim_sock.sendto(json.dumps(req, ensure_ascii=False).encode("utf-8"), (self.gos_ip, self.gos_aim_port))
            raw, _ = self._aim_sock.recvfrom(8192)
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return None

    def maybe_publish(self, payload: dict, force: bool = False) -> dict:
        """Publish fire pose JSON to GOS over UDP :9100, aim bridge :9110 (-> ROS 2 /m20/fire_alert), and HTTP :8088."""
        with self._lock:
            enabled = self.push_enabled
            now = time.time()
            if not force and (not enabled or (now - self._last_send_ts) < 0.2):
                return {"sent": False}
            self._last_send_ts = now
            fire_id = payload.get("fire_id") or ""
            confirmed = bool(payload.get("confirmed"))
            need_http = force or (confirmed and fire_id and (
                fire_id != self._confirmed_dispatched_id or (now - self._last_http_alert_ts) >= 2.0
            ))
            if need_http:
                self._last_http_alert_ts = now
                if fire_id:
                    self._confirmed_dispatched_id = fire_id

        udp_ok = False
        try:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._udp_sock.sendto(raw, (self.gos_ip, self.gos_udp_port))
            udp_ok = True
        except OSError:
            pass

        # Also forward to GOS m20_aim_bridge.py (:9110) so it transforms to `world` via /lio/odom & publishes ROS 2 `/m20/fire_alert`
        bridge_req = dict(payload)
        bridge_req["cmd"] = "fire_pose"
        bridge_resp = self._send_to_aim_bridge(bridge_req)
        if isinstance(bridge_resp, dict) and bridge_resp.get("ok"):
            wi = {
                "odom_valid": bool(bridge_resp.get("odom_valid", False)),
                "fire_world": bridge_resp.get("fire_world"),
                "standoff_world": bridge_resp.get("standoff_world"),
                "robot_pose_world": bridge_resp.get("robot_pose_world"),
            }
            with self._lock:
                self._last_world_info = wi
                self._last_world_info_ts = time.time()
                if self._last_payload is not None:
                    self._last_payload.update(wi)
            payload.update(wi)

        http_ok = False
        http_msg = ""
        if need_http and payload.get("detected"):
            def _post_bg(pl=dict(payload)):
                ok, msg, _ = self._http_post_json(
                    f"http://{self.gos_ip}:{self.gos_editor_port}/api/fire/alert", pl, timeout=0.9
                )
                with self._lock:
                    if ok:
                        self._http_sent_count += 1
                    self._last_http_status = msg
            if force:
                http_ok, http_msg, _ = self._http_post_json(
                    f"http://{self.gos_ip}:{self.gos_editor_port}/api/fire/alert", payload, timeout=1.0
                )
                with self._lock:
                    if http_ok:
                        self._http_sent_count += 1
                    self._last_http_status = http_msg
            else:
                threading.Thread(target=_post_bg, daemon=True).start()

        with self._lock:
            if udp_ok:
                self._sent_count += 1

        return {
            "sent": udp_ok or http_ok,
            "udp_ok": udp_ok,
            "bridge_ok": bool(bridge_resp and bridge_resp.get("ok")),
            "http_ok": http_ok,
            "http_msg": http_msg,
            "payload": payload,
        }

    def send_extinguish_done(self, fire_id: Optional[str] = None) -> dict:
        """Notify GOS that extinguishing is finished (triggers EXTINGUISHED_WAIT_RETURN on GOS)."""
        now_ts = round(time.time(), 3)
        with self._lock:
            fid = fire_id or self._active_fire_id or f"fire_{int(now_ts)}"
            self._extinguish_done_sent = True
            self._last_extinguish_done_ts = now_ts
        pkt = {
            "schema": "m20_orin_fire_pose/v2",
            "event": "extinguish_done",
            "fire_id": fid,
            "extinguish_done": True,
            "ts": now_ts,
        }
        udp_ok = False
        try:
            self._udp_sock.sendto(json.dumps(pkt, ensure_ascii=False).encode("utf-8"), (self.gos_ip, self.gos_udp_port))
            udp_ok = True
        except OSError:
            pass
        bridge_resp = self._send_to_aim_bridge({"cmd": "extinguish_done", "fire_id": fid, "ts": now_ts})
        http_ok, http_msg, _ = self._http_post_json(
            f"http://{self.gos_ip}:{self.gos_editor_port}/api/fire/extinguish_done", pkt, timeout=1.0
        )
        return {
            "ok": bool(udp_ok or http_ok or (bridge_resp and bridge_resp.get("ok"))),
            "fire_id": fid,
            "udp_ok": udp_ok,
            "ros2_ok": bool(bridge_resp and bridge_resp.get("ok")),
            "http_ok": http_ok,
            "http_msg": http_msg,
        }

    def clear_fire_alert(self) -> dict:
        """Reset active fire alert state on both Orin and GOS."""
        with self._lock:
            self._confirm_streak = 0
            self._last_xyz_base = None
            self._active_fire_id = ""
            self._confirmed_dispatched_id = ""
            self._gos_arrived = False
            self._gos_arrival_payload = None
            self._extinguish_done_sent = False
            self._last_world_info = None
        bridge_resp = self._send_to_aim_bridge({"cmd": "fire_clear"})
        try:
            pkt = {"schema": "m20_orin_fire_pose/v2", "event": "fire_cleared", "detected": False, "ts": round(time.time(), 3)}
            self._udp_sock.sendto(json.dumps(pkt).encode("utf-8"), (self.gos_ip, self.gos_udp_port))
        except OSError:
            pass
        return {"ok": True, "bridge_ok": bool(bridge_resp and bridge_resp.get("ok"))}

    def record_gos_arrived(self, body: dict) -> dict:
        """Handle GOS -> Orin arrival webhook (`POST /api/fire/gos_arrived`)."""
        with self._lock:
            self._gos_arrived = bool(body.get("arrived", True))
            self._gos_arrival_payload = dict(body)
            self._gos_arrival_payload["received_ts"] = round(time.time(), 3)
        return {"ok": True, "gos_arrived": self._gos_arrived, "received": self._gos_arrival_payload}

    def status(self) -> dict:
        with self._lock:
            return {
                "gos_ip": self.gos_ip,
                "gos_udp_port": self.gos_udp_port,
                "gos_aim_port": self.gos_aim_port,
                "gos_editor_port": self.gos_editor_port,
                "reachable": self._reachable,
                "hub_online": self._hub_online,
                "editor_online": self._editor_online,
                "rtt_ms": self._rtt_ms,
                "push_enabled": self.push_enabled,
                "standoff_m": self.standoff_m,
                "confirm_frames": self.confirm_frames,
                "sent_count": self._sent_count,
                "http_sent_count": self._http_sent_count,
                "last_http_status": self._last_http_status,
                "last_check_ts": self._last_check_ts,
                "active_fire_id": self._active_fire_id,
                "gos_arrived": self._gos_arrived,
                "gos_arrival": self._gos_arrival_payload,
                "gos_mission_status": self._gos_mission_status,
                "extinguish_done_sent": self._extinguish_done_sent,
                "last_payload": self._last_payload,
            }
