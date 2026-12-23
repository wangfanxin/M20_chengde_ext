#!/usr/bin/env python3
"""Mode B dual-stream worker for Hikvision/HIKMICRO HM-TD2068T-10/Q thermal cameras.

Stream 1 (Fast video): RTSP H.264 640x512 via GStreamer nvv4l2decoder (fallback FFmpeg)
Stream 2 (Radiometry): ISAPI jpegPicWithAppendData?format=json -> exact 640x512 float32 Celsius matrix
"""
import json
import os
import re
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth


COLORMAPS = {
    "inferno": cv2.COLORMAP_INFERNO,
    "jet": cv2.COLORMAP_JET,
    "turbo": cv2.COLORMAP_TURBO,
    "hot": cv2.COLORMAP_HOT,
    "magma": cv2.COLORMAP_MAGMA,
    "gray": None,
}


def parse_multipart_p2p(content_type: str, raw: bytes) -> Tuple[Optional[dict], Optional[bytes], Optional[np.ndarray]]:
    """Parse Hikvision multipart/form-data response into (meta_dict, jpeg_bytes, float32_temp_512x640)."""
    m = re.search(r"boundary=([^\s;]+)", content_type or "")
    if not m:
        return None, None, None
    boundary = ("--" + m.group(1).strip('"')).encode("ascii", errors="ignore")
    parts = raw.split(boundary)

    meta = None
    jpeg = None
    p2p_raw = None
    for part in parts:
        if b"\r\n\r\n" not in part:
            continue
        hdr, body = part.split(b"\r\n\r\n", 1)
        if body.endswith(b"\r\n"):
            body = body[:-2]
        hs = hdr.decode("utf-8", errors="ignore").lower()
        if "application/json" in hs:
            try:
                meta = json.loads(body.decode("utf-8", errors="ignore"))
            except Exception:
                pass
        elif "image/jpeg" in hs or body[:2] == b"\xff\xd8":
            jpeg = body
        elif "application/octet-stream" in hs or len(body) >= 640 * 512 * 2:
            p2p_raw = body

    temp_map = None
    if p2p_raw is not None:
        info = (meta or {}).get("JpegPictureWithAppendData", {})
        w = int(info.get("jpegPicWidth", 640))
        h = int(info.get("jpegPicHeight", 512))
        dlen = int(info.get("p2pDataLen", len(p2p_raw)))
        td_len = int(info.get("temperatureDataLength", 4))
        buf = p2p_raw[:dlen]
        if td_len == 4 and len(buf) >= w * h * 4:
            temp_map = np.frombuffer(buf[: w * h * 4], dtype="<f4").reshape((h, w)).copy()
        elif td_len == 2 and len(buf) >= w * h * 2:
            raw_u16 = np.frombuffer(buf[: w * h * 2], dtype="<u2").reshape((h, w)).astype(np.float32)
            scale = float(info.get("scale", 10.0) or 10.0)
            offset = float(info.get("offset", 0.0) or 0.0)
            temp_map = raw_u16 / scale - offset

    return meta, jpeg, temp_map


def detect_hotspots(
    temp_map: np.ndarray,
    thresh_c: float = 80.0,
    min_area_px: int = 12,
    max_items: int = 8,
) -> List[dict]:
    """Segment high-temperature fire-candidate regions from the 640x512 float32 temperature matrix."""
    mask = (temp_map >= float(thresh_c)).astype(np.uint8)
    if not np.any(mask):
        return []
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    hotspots = []
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        roi_mask = labels[y : y + h, x : x + w] == idx
        roi_temps = temp_map[y : y + h, x : x + w][roi_mask]
        max_c = float(roi_temps.max())
        mean_c = float(roi_temps.mean())
        # Peak pixel inside component
        masked_roi = np.where(roi_mask, temp_map[y : y + h, x : x + w], -1e9)
        py, px = np.unravel_index(int(np.argmax(masked_roi)), masked_roi.shape)
        hotspots.append(
            {
                "bbox": [x, y, w, h],
                "centroid_uv": [round(float(centroids[idx][0]), 1), round(float(centroids[idx][1]), 1)],
                "peak_uv": [int(x + px), int(y + py)],
                "max_c": round(max_c, 2),
                "mean_c": round(mean_c, 2),
                "area_px": area,
            }
        )
    hotspots.sort(key=lambda d: d["max_c"], reverse=True)
    return hotspots[:max_items]


class HikThermalCamera:
    """Runs parallel RTSP video decoder + ISAPI 640x512 float32 temperature matrix poller."""

    def __init__(self, cam_cfg: dict, target_temp_hz: float = 5.0):
        self.cam_id = cam_cfg["id"]
        self.role = cam_cfg.get("role", self.cam_id)
        self.label = cam_cfg.get("label", self.cam_id)
        self.ip = cam_cfg["ip"]
        self.model = cam_cfg.get("model", "HM-TD2068T-10/Q")
        self.serial = cam_cfg.get("serial", "")
        self.user = cam_cfg.get("user", "admin")
        self.password = cam_cfg["password"]
        self.rtsp_url = cam_cfg["rtsp_main"]
        self.target_temp_hz = float(target_temp_hz)

        self._lock = threading.Lock()
        self._p2p_io_lock = threading.Lock()
        self._p2p_sess = self._session()
        self._capture_priority = False
        self._stop = threading.Event()

        # Latest RTSP frame (BGR 512x640)
        self.rtsp_bgr: Optional[np.ndarray] = None
        self.rtsp_ts: float = 0.0
        self.rtsp_fps: float = 0.0
        self.rtsp_backend: str = "init"
        self.rtsp_error: str = ""

        # Latest full-frame temperature matrix (float32 512x640, Celsius) + aligned JPEG
        self.temp_map: Optional[np.ndarray] = None
        self.p2p_jpeg: Optional[bytes] = None
        self.temp_ts: float = 0.0
        self._last_temp_sig: Optional[bytes] = None
        self.temp_fps: float = 0.0
        self.temp_latency_ms: float = 0.0
        self.temp_error: str = ""
        self.temp_range: str = "automatic"

        # Computed stats
        self.min_c: Optional[float] = None
        self.max_c: Optional[float] = None
        self.mean_c: Optional[float] = None
        self.center_c: Optional[float] = None
        self.min_uv: Optional[List[int]] = None
        self.max_uv: Optional[List[int]] = None
        self.hotspots: List[dict] = []

        # Shared fire-detection settings (updated by server)
        self.fire_thresh_c: float = 80.0
        self.min_area_px: int = 12

        self._rtsp_thread = threading.Thread(target=self._rtsp_loop, daemon=True)
        self._temp_thread = threading.Thread(target=self._temp_loop, daemon=True)

    def start(self):
        self._ensure_p2p_mode()
        self._rtsp_thread.start()
        self._temp_thread.start()

    def stop(self):
        self._stop.set()

    def _session(self) -> requests.Session:
        sess = requests.Session()
        sess.auth = HTTPDigestAuth(self.user, self.password)
        return sess

    def _ensure_p2p_mode(self):
        """Read current temperatureRange and verify pixel-to-pixel_thermometry_data mode."""
        try:
            sess = self._session()
            r = sess.get(f"http://{self.ip}/ISAPI/Thermal/channels/1/thermometry/basicParam", timeout=4)
            if r.status_code == 200:
                m = re.search(r"<temperatureRange>(.*?)</temperatureRange>", r.text)
                if m:
                    with self._lock:
                        self.temp_range = m.group(1)
            rs = sess.get(f"http://{self.ip}/ISAPI/Thermal/channels/1/streamParam", timeout=4)
            if rs.status_code == 200 and "pixel-to-pixel_thermometry_data" not in rs.text:
                new_xml = re.sub(
                    r"<videoCodingType>.*?</videoCodingType>",
                    "<videoCodingType>pixel-to-pixel_thermometry_data</videoCodingType>",
                    rs.text,
                    count=1,
                )
                sess.put(
                    f"http://{self.ip}/ISAPI/Thermal/channels/1/streamParam",
                    data=new_xml.encode("utf-8"),
                    headers={"Content-Type": "application/xml"},
                    timeout=4,
                )
        except Exception as exc:
            with self._lock:
                self.temp_error = f"init_warn: {exc}"

    def set_temperature_range(self, new_range: str) -> Tuple[bool, str]:
        if new_range not in ("-20~150", "0~650", "automatic"):
            return False, f"Unsupported range: {new_range}"
        try:
            sess = self._session()
            r = sess.get(f"http://{self.ip}/ISAPI/Thermal/channels/1/thermometry/basicParam", timeout=4)
            r.raise_for_status()
            xml_new = re.sub(
                r"<temperatureRange>.*?</temperatureRange>",
                f"<temperatureRange>{new_range}</temperatureRange>",
                r.text,
                count=1,
            )
            rp = sess.put(
                f"http://{self.ip}/ISAPI/Thermal/channels/1/thermometry/basicParam",
                data=xml_new.encode("utf-8"),
                headers={"Content-Type": "application/xml"},
                timeout=4,
            )
            rp.raise_for_status()
            with self._lock:
                self.temp_range = new_range
            return True, new_range
        except Exception as exc:
            return False, str(exc)

    def _open_rtsp(self) -> Tuple[Optional[cv2.VideoCapture], str]:
        # Try Jetson GStreamer hardware decoder first if OpenCV has GStreamer enabled
        build_info = cv2.getBuildInformation()
        if "GStreamer:                   YES" in build_info or "GStreamer: YES" in build_info:
            gst = (
                f"rtspsrc location={self.rtsp_url} protocols=tcp latency=60 drop-on-latency=true ! "
                "rtph264depay ! h264parse ! nvv4l2decoder ! "
                "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! "
                "appsink max-buffers=1 drop=true sync=false"
            )
            cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                return cap, "gstreamer_nvv4l2"
            cap.release()

        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|stimeout;5000000"
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if cap.isOpened():
            return cap, "ffmpeg_tcp"
        cap.release()
        return None, "failed"

    def _rtsp_loop(self):
        fps_count = 0
        fps_t0 = time.monotonic()
        while not self._stop.is_set():
            cap, backend = self._open_rtsp()
            if cap is None:
                with self._lock:
                    self.rtsp_backend = "reconnecting"
                    self.rtsp_error = "RTSP open failed"
                self._stop.wait(2.0)
                continue

            with self._lock:
                self.rtsp_backend = backend
                self.rtsp_error = ""

            fail_streak = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    fail_streak += 1
                    if fail_streak >= 15:
                        with self._lock:
                            self.rtsp_error = "RTSP read stalled, reconnecting"
                        break
                    time.sleep(0.02)
                    continue
                fail_streak = 0
                now = time.time()
                fps_count += 1
                dt = time.monotonic() - fps_t0
                if dt >= 1.5:
                    fps = fps_count / dt
                    fps_count = 0
                    fps_t0 = time.monotonic()
                else:
                    fps = None

                with self._lock:
                    self.rtsp_bgr = frame
                    self.rtsp_ts = now
                    if fps is not None:
                        self.rtsp_fps = round(fps, 1)
            cap.release()
            self._stop.wait(1.0)

    def _temp_loop(self):
        url = f"http://{self.ip}/ISAPI/Thermal/channels/1/thermometry/jpegPicWithAppendData?format=json"
        fps_count = 0
        fps_t0 = time.monotonic()
        min_period = 1.0 / max(0.5, self.target_temp_hz)

        while not self._stop.is_set():
            if self._capture_priority:
                self._stop.wait(0.05)
                continue
            t0 = time.monotonic()
            try:
                with self._p2p_io_lock:
                    resp = self._p2p_sess.get(url, timeout=(2.0, 4.0))
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                _, jpeg, temp_map = parse_multipart_p2p(resp.headers.get("Content-Type", ""), resp.content)
                if temp_map is None:
                    raise RuntimeError("Empty temperature matrix")

                lat_ms = (time.monotonic() - t0) * 1000.0
                h, w = temp_map.shape
                vmin_idx = np.unravel_index(int(np.argmin(temp_map)), (h, w))
                vmax_idx = np.unravel_index(int(np.argmax(temp_map)), (h, w))
                min_c = float(temp_map[vmin_idx])
                max_c = float(temp_map[vmax_idx])
                mean_c = float(temp_map.mean())
                center_c = float(temp_map[h // 2, w // 2])

                with self._lock:
                    thresh = self.fire_thresh_c
                    min_area = self.min_area_px
                hotspots = detect_hotspots(temp_map, thresh_c=thresh, min_area_px=min_area)

                fps_count += 1
                dt = time.monotonic() - fps_t0
                fps = None
                if dt >= 2.0:
                    fps = fps_count / dt
                    fps_count = 0
                    fps_t0 = time.monotonic()

                # Detect Hikvision cached/frozen frames (identical matrix re-served during FFC/range switch)
                sig_bytes = temp_map[::32, ::32].tobytes()
                is_new_frame = (self._last_temp_sig is None) or (sig_bytes != self._last_temp_sig)
                self._last_temp_sig = sig_bytes

                with self._lock:
                    self.temp_map = temp_map
                    self.p2p_jpeg = jpeg
                    if is_new_frame:
                        self.temp_ts = time.time()
                    self.temp_latency_ms = round(lat_ms, 1)
                    self.temp_error = ""
                    self.min_c = round(min_c, 2)
                    self.max_c = round(max_c, 2)
                    self.mean_c = round(mean_c, 2)
                    self.center_c = round(center_c, 2)
                    self.min_uv = [int(vmin_idx[1]), int(vmin_idx[0])]
                    self.max_uv = [int(vmax_idx[1]), int(vmax_idx[0])]
                    self.hotspots = hotspots
                    if fps is not None:
                        self.temp_fps = round(fps, 1)
            except Exception as exc:
                with self._lock:
                    self.temp_error = str(exc)[:120]
                self._stop.wait(1.0)
                continue

            elapsed = time.monotonic() - t0
            if elapsed < min_period:
                self._stop.wait(min_period - elapsed)

    def query_temp_at(self, u: int, v: int) -> Optional[dict]:
        with self._lock:
            tm = self.temp_map
            if tm is None:
                return None
            h, w = tm.shape
            u = max(0, min(w - 1, int(u)))
            v = max(0, min(h - 1, int(v)))
            val = float(tm[v, u])
            y0, y1 = max(0, v - 1), min(h, v + 2)
            x0, x1 = max(0, u - 1), min(w, u + 2)
            patch_max = float(tm[y0:y1, x0:x1].max())
            return {
                "u": u,
                "v": v,
                "temp_c": round(val, 2),
                "patch_max_c": round(patch_max, 2),
            }

    def render_frame(
        self,
        view_mode: str = "rtsp",
        colormap_name: str = "inferno",
        draw_overlay: bool = True,
    ) -> Optional[np.ndarray]:
        """Render 640x512 BGR image either from RTSP stream or float32 temperature matrix + overlays."""
        with self._lock:
            rtsp_bgr = self.rtsp_bgr.copy() if self.rtsp_bgr is not None else None
            tm = self.temp_map.copy() if self.temp_map is not None else None
            min_c, max_c, mean_c, center_c = self.min_c, self.max_c, self.mean_c, self.center_c
            min_uv, max_uv = self.min_uv, self.max_uv
            hotspots = list(self.hotspots)
            rtsp_fps, temp_fps = self.rtsp_fps, self.temp_fps
            thresh_c = self.fire_thresh_c

        canvas = None
        if view_mode == "thermal_cmap" and tm is not None:
            lo = float(np.percentile(tm, 2))
            hi = max(lo + 1.0, float(tm.max()))
            norm = np.clip((tm - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
            cmap = COLORMAPS.get(colormap_name, cv2.COLORMAP_INFERNO)
            if cmap is None:
                canvas = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
            else:
                canvas = cv2.applyColorMap(norm, cmap)
        elif rtsp_bgr is not None:
            canvas = rtsp_bgr
        elif tm is not None:
            lo = float(np.percentile(tm, 2))
            hi = max(lo + 1.0, float(tm.max()))
            norm = np.clip((tm - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
            canvas = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
        else:
            canvas = np.zeros((512, 640, 3), dtype=np.uint8)
            cv2.putText(canvas, f"{self.cam_id} ({self.ip}) connecting...", (120, 260),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            return canvas

        if canvas.shape[:2] != (512, 640):
            canvas = cv2.resize(canvas, (640, 512), interpolation=cv2.INTER_LINEAR)

        if draw_overlay:
            # Draw high-temperature fire candidate boxes
            for idx, hs in enumerate(hotspots):
                x, y, w, h = hs["bbox"]
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 60, 255), 2)
                lbl = f"FIRE#{idx+1} {hs['max_c']:.1f}C"
                ty = max(18, y - 6)
                cv2.putText(canvas, lbl, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(canvas, lbl, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)

            # Max temp red crosshair
            if max_uv is not None and max_c is not None:
                mx, my = max_uv
                cv2.drawMarker(canvas, (mx, my), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
                txt = f"MAX {max_c:.1f}C"
                tx = min(mx + 10, 510)
                ty = max(20, my - 8)
                cv2.putText(canvas, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(canvas, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 120, 255), 1, cv2.LINE_AA)

            # Min temp cyan crosshair
            if min_uv is not None and min_c is not None:
                nx, ny = min_uv
                cv2.drawMarker(canvas, (nx, ny), (255, 200, 0), cv2.MARKER_CROSS, 14, 1)

            # Center crosshair
            cv2.drawMarker(canvas, (320, 256), (220, 220, 220), cv2.MARKER_TILTED_CROSS, 10, 1)

            # Top HUD bar
            cv2.rectangle(canvas, (0, 0), (640, 28), (15, 20, 30), -1)
            hud = (
                f"{self.role.upper()} {self.ip} | RTSP {rtsp_fps:.1f}fps | TEMP {temp_fps:.1f}Hz"
                + (f" | Max:{max_c:.1f}C Min:{min_c:.1f}C Ctr:{center_c:.1f}C" if max_c is not None else "")
            )
            cv2.putText(canvas, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 240, 255), 1, cv2.LINE_AA)
            if hotspots:
                cv2.putText(canvas, f"ALERT >={thresh_c:.0f}C", (515, 498),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 80, 255), 2, cv2.LINE_AA)

        return canvas

    def capture_sync_p2p(self) -> dict:
        """On-demand synchronous Mode A capture: exact pixel-aligned JPEG + 640x512 float32 Celsius matrix."""
        url = f"http://{self.ip}/ISAPI/Thermal/channels/1/thermometry/jpegPicWithAppendData?format=json"
        self._capture_priority = True
        try:
            with self._p2p_io_lock:
                t0 = time.time()
                resp = self._p2p_sess.get(url, timeout=(2.0, 4.0))
                resp.raise_for_status()
                t1 = time.time()
        finally:
            self._capture_priority = False
        meta, jpeg, temp_map = parse_multipart_p2p(resp.headers.get("Content-Type", ""), resp.content)
        if temp_map is None:
            raise RuntimeError(f"{self.cam_id}: failed to parse p2p temp matrix")
        h, w = temp_map.shape
        vmin_idx = np.unravel_index(int(np.argmin(temp_map)), (h, w))
        vmax_idx = np.unravel_index(int(np.argmax(temp_map)), (h, w))
        with self._lock:
            thresh = self.fire_thresh_c
            min_area = self.min_area_px
            rtsp_bgr = self.rtsp_bgr.copy() if self.rtsp_bgr is not None else None
            temp_range = self.temp_range
        hotspots = detect_hotspots(temp_map, thresh_c=thresh, min_area_px=min_area)
        return {
            "cam_id": self.cam_id,
            "ip": self.ip,
            "ts_start": t0,
            "ts_end": t1,
            "latency_ms": round((t1 - t0) * 1000.0, 1),
            "temp_range": temp_range,
            "meta": meta,
            "p2p_jpeg": jpeg,
            "temp_map": temp_map,
            "rtsp_bgr": rtsp_bgr,
            "min_c": round(float(temp_map[vmin_idx]), 2),
            "max_c": round(float(temp_map[vmax_idx]), 2),
            "mean_c": round(float(temp_map.mean()), 2),
            "center_c": round(float(temp_map[h // 2, w // 2]), 2),
            "min_uv": [int(vmin_idx[1]), int(vmin_idx[0])],
            "max_uv": [int(vmax_idx[1]), int(vmax_idx[0])],
            "hotspots": hotspots,
        }

    def snapshot_raw(self) -> dict:
        with self._lock:
            return {
                "rtsp_bgr": self.rtsp_bgr.copy() if self.rtsp_bgr is not None else None,
                "temp_map": self.temp_map.copy() if self.temp_map is not None else None,
                "temp_ts": self.temp_ts,
                "p2p_jpeg": self.p2p_jpeg,
                "summary": self._summary_locked(),
            }

    def _summary_locked(self) -> dict:
        now = time.time()
        return {
            "id": self.cam_id,
            "role": self.role,
            "label": self.label,
            "ip": self.ip,
            "model": self.model,
            "serial": self.serial,
            "rtsp_online": (now - self.rtsp_ts) < 3.0 if self.rtsp_ts else False,
            "rtsp_fps": self.rtsp_fps,
            "rtsp_backend": self.rtsp_backend,
            "rtsp_error": self.rtsp_error,
            "temp_online": (now - self.temp_ts) < 5.0 if self.temp_ts else False,
            "temp_fps": self.temp_fps,
            "temp_latency_ms": self.temp_latency_ms,
            "temp_error": self.temp_error,
            "temp_range": self.temp_range,
            "min_c": self.min_c,
            "max_c": self.max_c,
            "mean_c": self.mean_c,
            "center_c": self.center_c,
            "min_uv": self.min_uv,
            "max_uv": self.max_uv,
            "hotspots": list(self.hotspots),
        }

    def summary(self) -> dict:
        with self._lock:
            return self._summary_locked()
