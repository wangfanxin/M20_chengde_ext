#!/usr/bin/env python3
"""Orin Dual-Camera Thermal Vision Console (:8095) — 3 Modes:
  1. 采集模式 (Capture): Mode B live preview + Space-key triggered concurrent Mode A
     pixel-aligned JPEG + 640x512 float32 temp matrix capture with distance ruler tags & custom save path.
  2. 标定模式 (Calibrate & Train): Reserved workspace for stereo distance calibration & fire model training.
  3. 部署模式 (Deploy): Reserved workspace that loads Mode 2 artifacts & pushes 3D fire coords to GOS (10.21.31.104).
"""
import argparse
import concurrent.futures
import csv
import io
import json
import shutil
import threading
import time
import zipfile
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import cv2
import numpy as np

from fire_extinguish_controller import FireExtinguishController
from gos_bridge import GosFireBridge
from hik_thermal_client import COLORMAPS, HikThermalCamera
from solenoid_driver import SolenoidDriver
from stereo_ranging import StereoThermalRanger
from stereo_thermal_calib import (
    detect_thermal_chessboard,
    detect_thermal_chessboard_from_temp,
    run_stereo_calibration,
    temp_to_gray_u8,
)


class AppState:
    def __init__(self, cfg_path: Path, default_save_dir: Path):
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.save_dir = default_save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.calib_data_dir = Path.home() / "orin_detect_fire" / "calib_data" / "session_01"
        self.calib_out_dir = Path.home() / "orin_detect_fire" / "calib"
        self.calib_data_dir.mkdir(parents=True, exist_ok=True)
        self.calib_out_dir.mkdir(parents=True, exist_ok=True)

        self.lock = threading.RLock()
        self.capture_lock = threading.Lock()
        self.view_mode = "rtsp"         # "rtsp" | "thermal_cmap"
        self.colormap = "inferno"
        self.draw_overlay = True
        self.fire_thresh_c = 80.0
        self.min_area_px = 12
        self.jpeg_quality = 82
        self.group_by_distance = True   # save under dist_3.00m/ subfolders
        self.last_saved_dir: Path = None

        # Calibration state (Tab 2) — default 7x5 inner corners (for 8x6-square thermal chessboard)
        self.calib_cols = 7
        self.calib_rows = 5
        self.calib_square_mm = 30.0
        self.calib_source = "temp"      # "temp" | "rtsp"
        self.calib_use_clahe = False
        self.calib_preview_active = False
        self.calib_live = {
            "cam1": {"ok": False, "method": "", "corners": None, "ts": 0.0},
            "cam2": {"ok": False, "method": "", "corners": None, "ts": 0.0},
        }
        self.calib_busy = False
        self.calib_result = None
        existing_calib = self.calib_out_dir / "stereo_calib.json"
        if existing_calib.is_file():
            try:
                self.calib_result = json.loads(existing_calib.read_text(encoding="utf-8"))
            except Exception:
                pass
        self._calib_pair_coverage = []  # list of {"pair": name, "left_pts": [[u,v],...]}
        self._calib_thread = threading.Thread(target=self._calib_live_loop, daemon=True)

        # Deploy mode (Tab 3) — Training-free real-time stereo thermal 3D ranging + One-button Extinguish
        self.ranger = StereoThermalRanger(self.calib_result)
        self.deploy_active = False
        self.deploy_mode = "max_peak"           # "max_peak" | "ncc_rectified" | "hotspot_centroid"
        self.deploy_thresh_c = 80.0
        self.deploy_min_area_px = 3
        self.deploy_max_epi_dy = 10.0
        self.deploy_smooth_alpha = 0.45
        self.deploy_view = "thermal_cmap"       # "thermal_cmap" | "rtsp"
        self.deploy_result = {
            "ok": False,
            "ready": self.ranger.ready,
            "targets": [],
            "primary": None,
            "reason": "切换到 ③ 部署模式后自动启动实时双目测距",
            "calib": self.ranger.calib_meta,
            "diag": {},
        }
        self._deploy_thread = threading.Thread(target=self._deploy_loop, daemon=True)

        self.cams = {}
        for c in self.cfg["cameras"]:
            cam = HikThermalCamera(c, target_temp_hz=5.0)
            cam.fire_thresh_c = self.fire_thresh_c
            cam.min_area_px = self.min_area_px
            self.cams[c["id"]] = cam

        self.gos = GosFireBridge(
            gos_ip=self.cfg.get("gos_ip", "10.21.31.104"),
            gos_udp_port=9100,
            gos_aim_port=9110,
            gos_editor_port=8088,
            gos_hub_port=8090,
            push_enabled=True,
        )
        self.solenoid = SolenoidDriver(config_path=Path.home() / "orin_detect_fire" / "solenoid_config.json")
        self.fire_ctrl = FireExtinguishController(
            cams=self.cams,
            solenoid=self.solenoid,
            gos_ip=self.cfg.get("gos_ip", "10.21.31.104"),
            gos_aim_port=9110,
            config_path=Path.home() / "orin_detect_fire" / "fire_aim_config.json",
        )
        # Keep Tab 3 threshold synced with persisted user config
        self.deploy_thresh_c = float(self.fire_ctrl.cfg.get("min_fire_temp_c", 80.0))
        # Low-res preview stream parameters (Orin always uses full 640x512 internally for detection/aiming!)
        self.preview_width = 384
        self.preview_height = 308
        self.preview_jpeg_quality = 56
        self._stop = threading.Event()
        self._alert_thread = threading.Thread(target=self._alert_loop, daemon=True)

    def start(self):
        for cam in self.cams.values():
            cam.start()
        self._alert_thread.start()
        self._calib_thread.start()
        self._deploy_thread.start()

    def stop(self):
        self._stop.set()
        self.fire_ctrl.stop_service()
        self.gos.stop()
        for cam in self.cams.values():
            cam.stop()

    def _calib_live_loop(self):
        """Lightweight live chessboard detector (~2 Hz) running only while Tab 2 is active."""
        while not self._stop.is_set():
            with self.lock:
                active = self.calib_preview_active
                cols, rows = self.calib_cols, self.calib_rows
                src = self.calib_source
                use_clahe = self.calib_use_clahe
            if not active:
                self._stop.wait(0.35)
                continue
            for cid in ("cam1", "cam2"):
                cam = self.cams.get(cid)
                if not cam:
                    continue
                snap = cam.snapshot_raw()
                if src == "temp" and snap["temp_map"] is not None:
                    ok, corners, method = detect_thermal_chessboard_from_temp(
                        snap["temp_map"], (cols, rows), use_clahe=use_clahe
                    )
                elif snap["rtsp_bgr"] is not None:
                    gray = cv2.cvtColor(snap["rtsp_bgr"], cv2.COLOR_BGR2GRAY)
                    if use_clahe:
                        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
                    ok, corners, method = detect_thermal_chessboard(gray, (cols, rows), try_invert=True, use_sb=True)
                else:
                    continue
                with self.lock:
                    self.calib_live[cid] = {
                        "ok": bool(ok),
                        "method": method,
                        "corners": corners,
                        "ts": time.time(),
                    }
            self._stop.wait(0.25)

    def render_calib_frame(self, cid: str) -> np.ndarray:
        cam = self.cams[cid]
        snap = cam.snapshot_raw()
        with self.lock:
            cols, rows = self.calib_cols, self.calib_rows
            src = self.calib_source
            use_clahe = self.calib_use_clahe
            live = dict(self.calib_live.get(cid, {}))

        if src == "temp" and snap["temp_map"] is not None:
            gray = temp_to_gray_u8(snap["temp_map"], use_clahe=use_clahe)
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif snap["rtsp_bgr"] is not None:
            vis = snap["rtsp_bgr"].copy()
        else:
            vis = np.zeros((512, 640, 3), dtype=np.uint8)

        if vis.shape[:2] != (512, 640):
            vis = cv2.resize(vis, (640, 512))

        ok = bool(live.get("ok"))
        corners = live.get("corners")
        method = live.get("method", "")
        if ok and corners is not None and len(corners) == cols * rows:
            cv2.drawChessboardCorners(vis, (cols, rows), corners, True)
            border_col = (34, 197, 94)
            txt = f"{cam.role.upper()} {cam.ip} | CORNERS OK ({cols}x{rows}, {method})"
        else:
            border_col = (60, 80, 140)
            txt = f"{cam.role.upper()} {cam.ip} | Searching {cols}x{rows} chessboard ({src})..."

        cv2.rectangle(vis, (0, 0), (639, 511), border_col, 3)
        cv2.rectangle(vis, (0, 0), (640, 28), (12, 18, 30), -1)
        cv2.putText(vis, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (120, 255, 160) if ok else (210, 220, 240), 1, cv2.LINE_AA)
        return vis

    def list_calib_pairs(self) -> list:
        with self.lock:
            d = self.calib_data_dir
        if not d.is_dir():
            return []
        out = []
        for p in sorted(d.iterdir()):
            if p.is_dir() and (p / "meta.json").is_file():
                try:
                    m = json.loads((p / "meta.json").read_text(encoding="utf-8"))
                    out.append({
                        "pair_id": p.name,
                        "board": m.get("board"),
                        "methods": m.get("methods"),
                        "sync_skew_ms": m.get("sync_skew_ms"),
                        "left_bounds": m.get("left_bounds"),
                    })
                except Exception:
                    out.append({"pair_id": p.name})
        return out

    def calib_status(self) -> dict:
        with self.lock:
            c1 = self.calib_live["cam1"]
            c2 = self.calib_live["cam2"]
            res = self.calib_result
            return {
                "cols": self.calib_cols,
                "rows": self.calib_rows,
                "square_mm": self.calib_square_mm,
                "source": self.calib_source,
                "use_clahe": self.calib_use_clahe,
                "preview_active": self.calib_preview_active,
                "busy": self.calib_busy,
                "data_dir": str(self.calib_data_dir),
                "out_dir": str(self.calib_out_dir),
                "live": {
                    "cam1": {"ok": bool(c1["ok"]), "method": c1["method"]},
                    "cam2": {"ok": bool(c2["ok"]), "method": c2["method"]},
                },
                "pairs": self.list_calib_pairs(),
                "result": {
                    k: res.get(k) for k in [
                        "ok", "calibrated_at", "pairs_scanned", "pairs_used", "dropped_outliers",
                        "rms_left_px", "rms_right_px", "rms_stereo_px",
                        "epipolar_mean_dy_px", "epipolar_max_dy_px",
                        "baseline_mm", "baseline_m", "left_fov_deg",
                        "K_left", "D_left", "K_right", "D_right", "R", "T_mm",
                        "json_path", "yaml_path",
                    ] if k in res
                } if isinstance(res, dict) else None,
            }

    def update_calib_config(self, body: dict) -> dict:
        with self.lock:
            if "cols" in body:
                self.calib_cols = max(3, min(30, int(body["cols"])))
            if "rows" in body:
                self.calib_rows = max(3, min(30, int(body["rows"])))
            if "square_mm" in body:
                self.calib_square_mm = max(1.0, min(500.0, float(body["square_mm"])))
            if body.get("source") in ("temp", "rtsp"):
                self.calib_source = body["source"]
            if "use_clahe" in body:
                self.calib_use_clahe = bool(body["use_clahe"])
            if "preview_active" in body:
                self.calib_preview_active = bool(body["preview_active"])
        return {"ok": True, "calib": self.calib_status()}

    def capture_calib_pair(self) -> dict:
        """Concurrent Mode A capture + immediate left/right chessboard corner verification."""
        if not self.capture_lock.acquire(blocking=False):
            return {"ok": False, "error": "上一帧正在采集中，请稍候"}
        try:
            with self.lock:
                cols, rows = self.calib_cols, self.calib_rows
                sq_mm = self.calib_square_mm
                src = self.calib_source
                use_clahe = self.calib_use_clahe
                root = self.calib_data_dir

            root.mkdir(parents=True, exist_ok=True)
            results = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = {cid: pool.submit(cam.capture_sync_p2p) for cid, cam in self.cams.items()}
                for cid, fut in futs.items():
                    results[cid] = fut.result(timeout=6.0)

            ts_ends = [r["ts_end"] for r in results.values()]
            sync_skew_ms = round((max(ts_ends) - min(ts_ends)) * 1000.0, 1) if len(ts_ends) >= 2 else 0.0

            # Run chessboard corner detection on BOTH left & right immediately
            det = {}
            grays = {}
            for cid in ("cam1", "cam2"):
                r = results[cid]
                if src == "temp" and r["temp_map"] is not None:
                    g = temp_to_gray_u8(r["temp_map"], use_clahe=use_clahe)
                    ok, corners, method = detect_thermal_chessboard_from_temp(
                        r["temp_map"], (cols, rows), use_clahe=use_clahe
                    )
                elif r["rtsp_bgr"] is not None:
                    g = cv2.cvtColor(r["rtsp_bgr"], cv2.COLOR_BGR2GRAY)
                    if use_clahe:
                        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
                    ok, corners, method = detect_thermal_chessboard(g, (cols, rows), try_invert=True, use_sb=True)
                else:
                    g = temp_to_gray_u8(r["temp_map"], use_clahe=use_clahe)
                    ok, corners, method = detect_thermal_chessboard_from_temp(
                        r["temp_map"], (cols, rows), use_clahe=use_clahe
                    )
                grays[cid] = g
                det[cid] = (ok, corners, method)

            ok1, c1, m1 = det["cam1"]
            ok2, c2, m2 = det["cam2"]
            if not (ok1 and ok2):
                miss = []
                if not ok1:
                    miss.append("左相机(.212)")
                if not ok2:
                    miss.append("右相机(.211)")
                return {
                    "ok": False,
                    "error": f"{'、'.join(miss)} 未检测到完整 {cols}×{rows} 棋盘格角点！请确保完整棋盘格在双目共同视野内，并保持足够温差对比度。",
                }

            existing = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("pair_"))
            next_num = (int(existing[-1].split("_")[1]) + 1) if existing else 1
            pair_id = f"pair_{next_num:03d}_{datetime.now().strftime('%H%M%S')}"
            pair_dir = root / pair_id
            pair_dir.mkdir(parents=True, exist_ok=True)

            for cid, (ok, corners, method) in det.items():
                r = results[cid]
                np.save(pair_dir / f"{cid}_temp_c.npy", r["temp_map"])
                if r["p2p_jpeg"]:
                    (pair_dir / f"{cid}_p2p.jpg").write_bytes(r["p2p_jpeg"])
                if r["rtsp_bgr"] is not None:
                    cv2.imwrite(str(pair_dir / f"{cid}_rtsp.png"), r["rtsp_bgr"])
                vis = cv2.cvtColor(grays[cid], cv2.COLOR_GRAY2BGR)
                cv2.drawChessboardCorners(vis, (cols, rows), corners, True)
                cv2.imwrite(str(pair_dir / f"{cid}_corners.png"), vis)

            pts1 = c1.reshape(-1, 2)
            left_bounds = [
                round(float(pts1[:, 0].min()), 1),
                round(float(pts1[:, 1].min()), 1),
                round(float(pts1[:, 0].max()), 1),
                round(float(pts1[:, 1].max()), 1),
            ]
            meta = {
                "pair_id": pair_id,
                "timestamp": round(time.time(), 3),
                "board": {"cols": cols, "rows": rows, "square_mm": sq_mm},
                "source": src,
                "methods": {"cam1": m1, "cam2": m2},
                "sync_skew_ms": sync_skew_ms,
                "left_bounds": left_bounds,
            }
            (pair_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            return {
                "ok": True,
                "pair_id": pair_id,
                "sync_skew_ms": sync_skew_ms,
                "methods": {"cam1": m1, "cam2": m2},
                "download_zip_path": f"/api/calib/download_pair_zip?pair_id={quote(pair_id)}",
                "calib": self.calib_status(),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            self.capture_lock.release()

    def delete_calib_pair(self, pair_id: str = "") -> dict:
        with self.lock:
            root = self.calib_data_dir
        pairs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("pair_"))
        if not pairs:
            return {"ok": False, "error": "当前没有可删除的标定对"}
        if pair_id == "__ALL__":
            for p in pairs:
                shutil.rmtree(p, ignore_errors=True)
            return {"ok": True, "removed": f"全部 {len(pairs)} 对", "calib": self.calib_status()}
        target = (root / pair_id) if pair_id else pairs[-1]
        if not target.is_dir():
            return {"ok": False, "error": f"未找到 {pair_id}"}
        shutil.rmtree(target, ignore_errors=True)
        return {"ok": True, "removed": target.name, "calib": self.calib_status()}

    def execute_stereo_calibration(self) -> dict:
        with self.lock:
            if self.calib_busy:
                return {"ok": False, "error": "标定正在计算中，请稍候"}
            self.calib_busy = True
            cols, rows, sq_mm = self.calib_cols, self.calib_rows, self.calib_square_mm
            src, use_clahe = self.calib_source, self.calib_use_clahe
            data_dir, out_dir = self.calib_data_dir, self.calib_out_dir
        try:
            res = run_stereo_calibration(
                data_dir=data_dir,
                cols=cols,
                rows=rows,
                square_mm=sq_mm,
                out_dir=out_dir,
                source=src,
                use_clahe=use_clahe,
            )
            if res.get("ok"):
                with self.lock:
                    self.calib_result = res
                    self.ranger.load_calib(res)
                res["download_calib_zip"] = "/api/calib/download_result_zip"
            res["calib"] = self.calib_status()
            return res
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            with self.lock:
                self.calib_busy = False

    def _deploy_loop(self):
        """Real-time training-free stereo thermal 3D ranging loop (runs when Tab 3 or GOS push is active)."""
        while not self._stop.is_set():
            with self.lock:
                active = self.deploy_active or self.gos.push_enabled
                mode = self.deploy_mode
                thresh = self.deploy_thresh_c
                min_area = self.deploy_min_area_px
                max_dy = self.deploy_max_epi_dy
                smooth_a = self.deploy_smooth_alpha
            if not active:
                self._stop.wait(0.30)
                continue
            s1 = self.cams["cam1"].snapshot_raw()
            s2 = self.cams["cam2"].snapshot_raw()
            res = self.ranger.estimate(
                s1.get("temp_map"),
                s2.get("temp_map"),
                thresh_c=thresh,
                min_area_px=min_area,
                mode=mode,
                max_epi_dy_px=max_dy,
                smooth_alpha=smooth_a,
            )
            with self.lock:
                self.deploy_result = res
            primary = res.get("primary") if isinstance(res, dict) else None
            if isinstance(primary, dict) and isinstance(primary.get("xyz_m"), (list, tuple)) and len(primary["xyz_m"]) >= 3:
                z_cal = float(primary["xyz_m"][2])
                if 0.35 <= z_cal <= 8.0:
                    self.fire_ctrl.calibrated_range_m = z_cal
                    self.fire_ctrl.calibrated_range_ts = time.time()
            self._stop.wait(0.20)

    def deploy_status(self) -> dict:
        with self.lock:
            return {
                "active": self.deploy_active,
                "ready": self.ranger.ready,
                "mode": self.deploy_mode,
                "thresh_c": self.deploy_thresh_c,
                "min_area_px": self.deploy_min_area_px,
                "max_epi_dy": self.deploy_max_epi_dy,
                "smooth_alpha": self.deploy_smooth_alpha,
                "view": self.deploy_view,
                "gos_push": self.gos.push_enabled,
                "calib": self.ranger.calib_meta,
                "result": self.deploy_result,
            }

    def update_deploy_config(self, body: dict) -> dict:
        with self.lock:
            if "active" in body:
                self.deploy_active = bool(body["active"])
            if body.get("mode") in ("hotspot_centroid", "ncc_rectified", "max_peak"):
                if self.deploy_mode != body["mode"]:
                    self.ranger.reset_smoother()
                self.deploy_mode = body["mode"]
            if "thresh_c" in body:
                self.deploy_thresh_c = max(15.0, min(650.0, float(body["thresh_c"])))
                self.fire_ctrl.update_config({"min_fire_temp_c": self.deploy_thresh_c})
            if "min_area_px" in body:
                self.deploy_min_area_px = max(1, min(5000, int(body["min_area_px"])))
            if "max_epi_dy" in body:
                self.deploy_max_epi_dy = max(1.0, min(40.0, float(body["max_epi_dy"])))
            if "smooth_alpha" in body:
                self.deploy_smooth_alpha = max(0.0, min(1.0, float(body["smooth_alpha"])))
                if self.deploy_smooth_alpha == 0.0:
                    self.ranger.reset_smoother()
            if body.get("view") in ("thermal_cmap", "rtsp"):
                self.deploy_view = body["view"]
            if "gos_push" in body:
                with self.gos._lock:
                    self.gos.push_enabled = bool(body["gos_push"])
        return {"ok": True, "deploy": self.deploy_status()}

    def deploy_measure_sync(self) -> dict:
        """Concurrent Mode A sync capture + immediate stereo 3D triangulation for field ruler tests."""
        if not self.capture_lock.acquire(blocking=False):
            return {"ok": False, "error": "上一帧正在抓拍中，请稍候"}
        try:
            with self.lock:
                mode = self.deploy_mode
                thresh = self.deploy_thresh_c
                min_area = self.deploy_min_area_px
                max_dy = self.deploy_max_epi_dy

            results = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = {cid: pool.submit(cam.capture_sync_p2p) for cid, cam in self.cams.items()}
                for cid, fut in futs.items():
                    results[cid] = fut.result(timeout=6.0)

            ts_ends = [r["ts_end"] for r in results.values()]
            sync_skew_ms = round((max(ts_ends) - min(ts_ends)) * 1000.0, 1) if len(ts_ends) >= 2 else 0.0
            res = self.ranger.estimate(
                results["cam1"].get("temp_map"),
                results["cam2"].get("temp_map"),
                thresh_c=thresh,
                min_area_px=min_area,
                mode=mode,
                max_epi_dy_px=max_dy,
                smooth_alpha=0.0,
            )
            res["sync_skew_ms"] = sync_skew_ms
            with self.lock:
                self.deploy_result = res
            return {"ok": True, "sync_skew_ms": sync_skew_ms, "result": res}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            self.capture_lock.release()

    def render_deploy_frame(self, cid: str) -> np.ndarray:
        """Render Tab 3 live stereo 3D thermal ranging frame with bounding boxes & (X, Y, Z) callouts."""
        cam = self.cams[cid]
        snap = cam.snapshot_raw()
        with self.lock:
            view = self.deploy_view
            cmap_name = self.colormap
            thresh = self.deploy_thresh_c
            mode = self.deploy_mode
            res = dict(self.deploy_result) if isinstance(self.deploy_result, dict) else {}

        tm = snap.get("temp_map")
        if view == "thermal_cmap" and tm is not None:
            lo = float(np.percentile(tm, 2.0))
            hi = max(lo + 1.0, float(tm.max()))
            norm = np.clip((tm - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
            cmap_id = COLORMAPS.get(cmap_name, cv2.COLORMAP_INFERNO)
            vis = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR) if cmap_id is None else cv2.applyColorMap(norm, cmap_id)
        elif snap.get("rtsp_bgr") is not None:
            vis = snap["rtsp_bgr"].copy()
        else:
            vis = np.zeros((512, 640, 3), dtype=np.uint8)

        if vis.shape[:2] != (512, 640):
            vis = cv2.resize(vis, (640, 512))

        targets = res.get("targets") or []
        is_left = (cid == "cam1")
        fc_st = self.fire_ctrl.status()
        fv = fc_st.get("vision") or {}
        fcfg = fc_st.get("config") or {}
        primary = res.get("primary")

        # 1) 视野中心框 (center tolerance box + small center crosshair)
        tx = int(fcfg.get("tol_x_px", 24))
        ty = int(fcfg.get("tol_y_px", 22))
        box_col = (50, 235, 110) if fv.get("aligned") else (90, 140, 200)
        cv2.rectangle(vis, (320 - tx, 256 - ty), (320 + tx, 256 + ty), box_col, 1)
        cv2.line(vis, (320 - 14, 256), (320 + 14, 256), box_col, 1)
        cv2.line(vis, (320, 256 - 14), (320, 256 + 14), box_col, 1)

        # 2) 两眼图里的最高温度 X 标识 (per-eye highest-temp X marker ONLY, no per-eye boxes!)
        eye_uv = fv.get("left_uv") if is_left else fv.get("right_uv")
        eye_c = fv.get("left_max_c") if is_left else fv.get("right_max_c")
        if eye_uv is None and primary:
            eye_uv = primary.get("left_uv") if is_left else primary.get("right_uv")
            eye_c = primary.get("temp_c")
        if eye_uv is not None:
            u, v = int(round(eye_uv[0])), int(round(eye_uv[1]))
            cv2.drawMarker(vis, (u, v), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
            lbl = f"{float(eye_c):.1f}C" if eye_c is not None else ""
            if primary and isinstance(primary.get("xyz_m"), (list, tuple)) and len(primary["xyz_m"]) >= 3:
                lbl = f"{lbl} Z={primary['xyz_m'][2]:.2f}m".strip()
            if lbl:
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                lx = max(4, min(636 - tw - 6, u + 10))
                ly = max(th + 34, v - 10)
                cv2.rectangle(vis, (lx - 2, ly - th - 4), (lx + tw + 4, ly + 4), (10, 16, 28), -1)
                cv2.putText(vis, lbl, (lx + 1, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)

        # 3) 共同的瞄准框（下移 15pix 的唯一瞄准框）
        if fv.get("avg_uv") is not None and (fc_st.get("active") or fv.get("valid")):
            au, av = int(round(fv["avg_uv"][0])), int(round(fv["avg_uv"][1]))
            acol = (50, 255, 120) if fv.get("aligned") else (30, 140, 255)
            cv2.rectangle(vis, (max(0, au - 14), max(0, av - 14)), (min(639, au + 14), min(511, av + 14)), acol, 2)
            cv2.circle(vis, (au, av), 2, acol, -1)

        # HUD top bar
        cv2.rectangle(vis, (0, 0), (640, 28), (10, 16, 28), -1)
        if fc_st.get("active"):
            ex = fv.get("err_x_px") or 0.0
            ey = fv.get("err_y_px") or 0.0
            hud = f"{cam.role.upper()} | {fc_st['state']} Err=({ex:+.0f},{ey:+.0f})px Z={fc_st.get('z_cmd',0.0):+.2f} Yaw={fc_st['yaw_cmd']:+.2f} Pitch={fc_st['pitch_cmd']:+.2f}"
            col = (50, 255, 140) if fv.get("aligned") else (0, 210, 255)
        elif primary:
            px, py, pz = primary["xyz_m"]
            hud = f"{cam.role.upper()} {cam.ip} | #{1} Z={pz:.2f}m R={primary['range_m']:.2f}m d={primary['disparity_rect_px']:.1f}px |dy|={primary['epipolar_dy_px']:.1f}px"
            col = (110, 255, 160)
        else:
            hud = f"{cam.role.upper()} {cam.ip} | {mode} >= {thresh:.0f}C | No matched stereo target"
            col = (210, 220, 240)
        cv2.putText(vis, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
        return vis

    def _alert_loop(self):
        while not self._stop.is_set():
            summaries = {cid: cam.summary() for cid, cam in self.cams.items()}
            with self.lock:
                thresh = self.deploy_thresh_c if (self.deploy_active or self.gos.push_enabled) else self.fire_thresh_c
                primary = self.deploy_result.get("primary") if isinstance(self.deploy_result, dict) else None
                xyz = primary["xyz_m"] if (primary and (self.deploy_active or self.gos.push_enabled)) else None
            payload = self.gos.build_alert_payload(
                summaries,
                fire_thresh_c=thresh,
                stereo_xyz_m=xyz,
                primary_meta=primary,
                frame_id="base_link",
            )
            if xyz is not None:
                self.gos.maybe_publish(payload)
            self._stop.wait(0.25)

    def send_fire_target_to_gos(self, body=None) -> dict:
        """Immediately dispatch current stereo 3D fire pose (with orientation + 1.2m standoff) to GOS."""
        body = body or {}
        summaries = {cid: cam.summary() for cid, cam in self.cams.items()}
        with self.lock:
            thresh = self.deploy_thresh_c
            primary = self.deploy_result.get("primary") if isinstance(self.deploy_result, dict) else None
            xyz = primary["xyz_m"] if primary else None

        # Allow optional manual bench override xyz_cam=[x_r, y_d, z_f] for dry testing without a flame
        if body.get("xyz_cam") and len(body["xyz_cam"]) == 3:
            xyz = [float(v) for v in body["xyz_cam"]]
            primary = primary or {"temp_max_c": float(body.get("max_temp_c", max(thresh + 20.0, 120.0)))}

        if xyz is None:
            return {
                "ok": False,
                "error": f"当前未锁定双目 3D 火源（请确保处于 ③ 部署模式且热源 ≥ {thresh:.0f}°C 在双目共同视野内）",
            }
        if "standoff_m" in body:
            self.gos.standoff_m = max(0.4, min(5.0, float(body["standoff_m"])))

        payload = self.gos.build_alert_payload(
            summaries,
            fire_thresh_c=thresh,
            stereo_xyz_m=xyz,
            primary_meta=primary,
            frame_id="base_link",
            force_confirm=True,
        )
        res = self.gos.maybe_publish(payload, force=True)
        return {
            "ok": bool(res.get("sent") or res.get("bridge_ok")),
            "dispatch": {
                "udp_9100": res.get("udp_ok"),
                "ros2_bridge_9110": res.get("bridge_ok"),
                "http_8088": res.get("http_ok"),
                "http_msg": res.get("http_msg"),
            },
            "payload": res.get("payload", payload),
        }

    def update_settings(self, body: dict):
        with self.lock:
            if body.get("view_mode") in ("rtsp", "thermal_cmap"):
                self.view_mode = body["view_mode"]
            if body.get("colormap") in COLORMAPS:
                self.colormap = body["colormap"]
            if "draw_overlay" in body:
                self.draw_overlay = bool(body["draw_overlay"])
            if "fire_thresh_c" in body:
                self.fire_thresh_c = max(20.0, min(650.0, float(body["fire_thresh_c"])))
            if "min_area_px" in body:
                self.min_area_px = max(1, min(5000, int(body["min_area_px"])))
            if "group_by_distance" in body:
                self.group_by_distance = bool(body["group_by_distance"])
            thresh = self.fire_thresh_c
            min_area = self.min_area_px
        for cam in self.cams.values():
            with cam._lock:
                cam.fire_thresh_c = thresh
                cam.min_area_px = min_area

    def set_save_dir(self, path_str: str) -> dict:
        raw = (path_str or "").strip()
        if not raw:
            return {"ok": False, "error": "保存路径不能为空"}
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = Path.home() / "orin_detect_fire" / "datasets" / p
        try:
            p.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            return {"ok": False, "error": f"无法创建目录: {exc}"}
        with self.lock:
            self.save_dir = p
            self.last_saved_dir = None
        return {"ok": True, "save_dir": str(p), "dataset_stats": self.dataset_stats()}

    def get_settings(self) -> dict:
        with self.lock:
            return {
                "view_mode": self.view_mode,
                "colormap": self.colormap,
                "draw_overlay": self.draw_overlay,
                "fire_thresh_c": self.fire_thresh_c,
                "min_area_px": self.min_area_px,
                "save_dir": str(self.save_dir),
                "group_by_distance": self.group_by_distance,
            }

    def dataset_stats(self) -> dict:
        with self.lock:
            root = self.save_dir
        idx_csv = root / "index.csv"
        by_dist = {}
        recent = []
        total = 0
        if idx_csv.is_file():
            try:
                with idx_csv.open("r", encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                total = len(rows)
                for row in rows:
                    dk = f"{float(row.get('distance_m', 0)):.2f}m"
                    by_dist[dk] = by_dist.get(dk, 0) + 1
                recent = [
                    {
                        "frame_id": r.get("frame_id", ""),
                        "distance_m": r.get("distance_m", ""),
                        "has_fire": r.get("has_fire", ""),
                        "scene_tag": r.get("scene_tag", ""),
                        "cam1_max_c": r.get("cam1_max_c", ""),
                        "cam2_max_c": r.get("cam2_max_c", ""),
                        "disparity_u": r.get("disparity_u", ""),
                        "sync_skew_ms": r.get("sync_skew_ms", ""),
                        "rel_dir": r.get("rel_dir", ""),
                    }
                    for r in reversed(rows[-12:])
                ]
            except Exception:
                pass
        return {
            "save_dir": str(root),
            "total": total,
            "by_distance": dict(sorted(by_dist.items(), key=lambda kv: float(kv[0].rstrip("m")))),
            "recent": recent,
        }

    def capture_stereo_sample(self, distance_m: float, has_fire: bool = True, scene_tag: str = "") -> dict:
        """Trigger concurrent Mode A capture on Cam1 + Cam2 and save aligned dataset sample."""
        if not self.capture_lock.acquire(blocking=False):
            return {"ok": False, "error": "上一帧正在采集中，请稍候"}
        try:
            with self.lock:
                root = self.save_dir
                group_dist = self.group_by_distance
                settings = self.get_settings()

            root.mkdir(parents=True, exist_ok=True)
            t_trigger = time.time()

            # Concurrent Mode A capture on both cameras so stereo time skew is minimal
            results = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = {cid: pool.submit(cam.capture_sync_p2p) for cid, cam in self.cams.items()}
                for cid, fut in futs.items():
                    results[cid] = fut.result(timeout=6.0)

            ts_ends = [r["ts_end"] for r in results.values()]
            sync_skew_ms = round((max(ts_ends) - min(ts_ends)) * 1000.0, 1) if len(ts_ends) >= 2 else 0.0

            # Next sequential index
            idx_csv = root / "index.csv"
            next_idx = 1
            if idx_csv.is_file():
                try:
                    with idx_csv.open("r", encoding="utf-8") as f:
                        next_idx = sum(1 for _ in f)  # header is 1, so len lines == next 1-based id
                    if next_idx < 1:
                        next_idx = 1
                except Exception:
                    next_idx = 1

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
            frame_id = f"f{next_idx:04d}_d{distance_m:.2f}m_{stamp}"
            parent = (root / f"dist_{distance_m:.2f}m") if group_dist else root
            sample_dir = parent / frame_id
            sample_dir.mkdir(parents=True, exist_ok=True)

            cmap_id = COLORMAPS.get(settings["colormap"], cv2.COLORMAP_INFERNO)
            for cid, res in results.items():
                tm = res["temp_map"]
                np.save(sample_dir / f"{cid}_temp_c.npy", tm)
                if res["p2p_jpeg"]:
                    (sample_dir / f"{cid}_p2p.jpg").write_bytes(res["p2p_jpeg"])
                if res["rtsp_bgr"] is not None:
                    cv2.imwrite(str(sample_dir / f"{cid}_rtsp.png"), res["rtsp_bgr"])
                lo = float(np.percentile(tm, 2))
                hi = max(lo + 1.0, float(tm.max()))
                norm = np.clip((tm - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
                cm = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR) if cmap_id is None else cv2.applyColorMap(norm, cmap_id)
                cv2.imwrite(str(sample_dir / f"{cid}_cmap.png"), cm)

            c1 = results.get("cam1", {})
            c2 = results.get("cam2", {})
            disp_u = ""
            if c1.get("max_uv") and c2.get("max_uv"):
                disp_u = str(c1["max_uv"][0] - c2["max_uv"][0])

            meta = {
                "frame_id": frame_id,
                "timestamp": round(t_trigger, 3),
                "distance_m": round(float(distance_m), 3),
                "has_fire": bool(has_fire),
                "scene_tag": scene_tag.strip(),
                "sync_skew_ms": sync_skew_ms,
                "disparity_u_max_px": int(disp_u) if disp_u != "" else None,
                "settings": settings,
                "cameras": {
                    cid: {
                        "ip": r["ip"],
                        "latency_ms": r["latency_ms"],
                        "temp_range": r["temp_range"],
                        "min_c": r["min_c"],
                        "max_c": r["max_c"],
                        "mean_c": r["mean_c"],
                        "center_c": r["center_c"],
                        "min_uv": r["min_uv"],
                        "max_uv": r["max_uv"],
                        "hotspots": r["hotspots"],
                    }
                    for cid, r in results.items()
                },
            }
            (sample_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            # Append to index.csv
            fieldnames = [
                "frame_id", "timestamp", "distance_m", "has_fire", "scene_tag",
                "cam1_max_c", "cam1_max_u", "cam1_max_v",
                "cam2_max_c", "cam2_max_u", "cam2_max_v",
                "disparity_u", "sync_skew_ms", "rel_dir",
            ]
            write_header = not idx_csv.is_file() or idx_csv.stat().st_size == 0
            rel_dir = str(sample_dir.relative_to(root))
            csv_row = {
                "frame_id": frame_id,
                "timestamp": round(t_trigger, 3),
                "distance_m": f"{distance_m:.2f}",
                "has_fire": "1" if has_fire else "0",
                "scene_tag": scene_tag.strip(),
                "cam1_max_c": c1.get("max_c", ""),
                "cam1_max_u": c1.get("max_uv", ["", ""])[0],
                "cam1_max_v": c1.get("max_uv", ["", ""])[1],
                "cam2_max_c": c2.get("max_c", ""),
                "cam2_max_u": c2.get("max_uv", ["", ""])[0],
                "cam2_max_v": c2.get("max_uv", ["", ""])[1],
                "disparity_u": disp_u,
                "sync_skew_ms": sync_skew_ms,
                "rel_dir": rel_dir,
            }
            with idx_csv.open("a", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                if write_header:
                    w.writeheader()
                w.writerow(csv_row)

            with self.lock:
                self.last_saved_dir = sample_dir

            return {
                "ok": True,
                "frame_id": frame_id,
                "rel_dir": rel_dir,
                "download_zip_path": f"/api/download_zip?rel_dir={quote(rel_dir)}",
                "csv_row": csv_row,
                "sync_skew_ms": sync_skew_ms,
                "cam1_max_c": c1.get("max_c"),
                "cam2_max_c": c2.get("max_c"),
                "disparity_u": disp_u,
                "dataset_stats": self.dataset_stats(),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            self.capture_lock.release()

    def undo_last_capture(self) -> dict:
        with self.capture_lock:
            with self.lock:
                root = self.save_dir
            idx_csv = root / "index.csv"
            if not idx_csv.is_file():
                return {"ok": False, "error": "当前目录没有可撤销的记录"}
            with idx_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames
                rows = list(reader)
            if not rows:
                return {"ok": False, "error": "当前目录记录为空"}
            last = rows.pop()
            rel_dir = last.get("rel_dir", "")
            target = (root / rel_dir).resolve()
            if rel_dir and str(target).startswith(str(root.resolve())) and target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            with idx_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(rows)
            return {
                "ok": True,
                "removed": last.get("frame_id", rel_dir),
                "dataset_stats": self.dataset_stats(),
            }


APP: AppState = None


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>火源识别控制台</title>
<style>
  :root {
    --bg: #0b1220; --card: #111b2e; --card2: #162238; --border: #233352;
    --text: #e6eefc; --muted: #8ea2c4; --blue: #3b82f6; --green: #22c55e;
    --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background: var(--bg); color: var(--text); }
  .topbar {
    position: sticky; top: 0; z-index: 50;
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    background: #080e1a; border-bottom: 1px solid var(--border); padding: 10px 18px;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 16px; }
  .brand .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
  .badges { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .badge { padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1a2742; color: var(--muted); border: 1px solid var(--border); }
  .badge.ok { background: rgba(34,197,94,.16); color: #86efac; border-color: rgba(34,197,94,.4); }
  .badge.warn { background: rgba(245,158,11,.16); color: #fde68a; border-color: rgba(245,158,11,.4); }
  .badge.alert { background: rgba(239,68,68,.25); color: #fca5a5; border-color: rgba(239,68,68,.6); }

  .tabs {
    display: flex; gap: 8px; padding: 12px 18px 0; max-width: 1480px; margin: 0 auto;
  }
  .tab {
    padding: 10px 22px; border-radius: 10px 10px 0 0; font-weight: 700; font-size: 14px;
    background: #121d33; color: var(--muted); cursor: pointer; border: 1px solid var(--border); border-bottom: none;
    transition: .15s;
  }
  .tab:hover { color: var(--text); }
  .tab.active { background: var(--card); color: #60a5fa; border-color: #3b82f6; }

  .wrap { max-width: 1480px; margin: 0 auto; padding: 0 18px 24px; }
  .mode-panel {
    display: none; background: var(--card); border: 1px solid var(--border); border-radius: 0 12px 12px 12px; padding: 14px;
  }
  .mode-panel.active { display: block; }

  .bar {
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    background: #0d1628; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; margin-bottom: 12px;
  }
  .bar.capture-bar { border-color: #2c4a7c; background: #0e1c36; }
  .bar.space-armed { border-color: var(--green); box-shadow: 0 0 0 1px rgba(34,197,94,.45), 0 0 18px rgba(34,197,94,.18); }
  .grp { display: flex; align-items: center; gap: 6px; font-size: 13px; color: var(--muted); }
  select, input[type=text], input[type=number] {
    background: #091020; color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 5px 8px; font-size: 13px;
  }
  input[type=range] { accent-color: var(--amber); width: 100px; }
  .btn {
    border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; font-size: 13px; font-weight: 600;
    cursor: pointer; background: #1a2946; color: var(--text); transition: .15s; white-space: nowrap;
  }
  .btn:hover:not(:disabled) { background: #24375c; }
  .btn:disabled { opacity: .5; cursor: not-allowed; }
  .btn-xs { padding: 3px 8px; font-size: 12px; border-radius: 6px; }
  .btn-primary { background: var(--blue); border-color: var(--blue); color: #fff; }
  .btn-primary:hover:not(:disabled) { background: #2563eb; }
  .btn-green { background: #15803d; border-color: #22c55e; color: #fff; }
  .btn-green:hover:not(:disabled) { background: #166534; }
  .btn-amber { background: #b45309; border-color: #f59e0b; color: #fff; }
  .btn-red { background: #991b1b; border-color: #ef4444; color: #fff; }

  .cam-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 1080px) { .cam-grid { grid-template-columns: 1fr; } }
  .cam-card {
    background: #0d1628; border: 1px solid var(--border); border-radius: 12px; overflow: hidden; transition: box-shadow .15s;
  }
  .cam-card.flash { box-shadow: 0 0 0 3px var(--green), 0 0 24px rgba(34,197,94,.6); }
  .cam-hdr {
    display: flex; align-items: center; justify-content: space-between; padding: 8px 12px;
    background: var(--card2); border-bottom: 1px solid var(--border); font-size: 13px;
  }
  .cam-title { font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .cam-meta { color: var(--muted); font-family: Consolas, monospace; font-size: 12px; }
  .stage { position: relative; width: 100%; aspect-ratio: 640 / 512; background: #000; cursor: crosshair; user-select: none; }
  .stage img { width: 100%; height: 100%; display: block; object-fit: contain; }
  .hover-tip {
    position: absolute; pointer-events: none; display: none; z-index: 10;
    background: rgba(8,14,26,.92); border: 1px solid #60a5fa; color: #fff;
    padding: 4px 8px; border-radius: 6px; font-family: Consolas, monospace; font-size: 12px; white-space: nowrap;
  }
  .stats-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; padding: 9px 12px;
    border-top: 1px solid var(--border);
  }
  .stat { background: #142038; border: 1px solid var(--border); border-radius: 8px; padding: 5px 9px; }
  .stat .k { font-size: 11px; color: var(--muted); }
  .stat .v { font-size: 15px; font-weight: 700; font-family: Consolas, monospace; margin-top: 2px; }
  .v.hot { color: #fb7185; }
  .v.cold { color: #38bdf8; }

  .dataset-panel {
    margin-top: 12px; background: #0d1628; border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }
  .dist-pills { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 10px; }
  .dist-pill {
    font-family: Consolas, monospace; font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: #162642; border: 1px solid #2c4a7c; color: #93c5fd;
  }
  table.tbl { width: 100%; border-collapse: collapse; font-size: 12px; font-family: Consolas, monospace; }
  table.tbl th, table.tbl td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #1c2a45; }
  table.tbl th { color: var(--muted); font-family: inherit; }

  .placeholder-box {
    min-height: 420px; display: flex; flex-direction: column; align-items: center; justify-content: center;
    text-align: center; gap: 14px; padding: 30px; color: var(--muted);
    background: #0d1628; border: 1px dashed #2e446e; border-radius: 12px;
  }
  .placeholder-box h2 { margin: 0; color: var(--text); font-size: 20px; }
  .placeholder-cards { display: grid; grid-template-columns: repeat(3, minmax(220px, 1fr)); gap: 12px; width: 100%; max-width: 920px; margin-top: 8px; }
  @media (max-width: 860px) { .placeholder-cards { grid-template-columns: 1fr; } }
  .pcard { background: #132038; border: 1px solid var(--border); border-radius: 10px; padding: 14px; text-align: left; }
  .pcard b { color: #93c5fd; display: block; margin-bottom: 6px; font-size: 14px; }
  .pcard p { margin: 0; font-size: 12.5px; line-height: 1.55; color: var(--muted); }

  #toast {
    position: fixed; right: 18px; bottom: 18px; padding: 10px 16px; border-radius: 9px;
    background: #1d4ed8; color: #fff; font-size: 13px; font-weight: 600; display: none; z-index: 99;
    box-shadow: 0 6px 20px rgba(0,0,0,.45);
  }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <span class="dot"></span>
      <span>火源识别控制台（Orin 双目红外 · 采集 / 标定 / 测距与一键灭火）</span>
    </div>
    <div class="badges">
      <span class="badge" id="bdFire">火情监测: 检测中...</span>
      <span class="badge" id="bdWinSaver">💻 笔记本存储: 检测中...</span>
      <span class="badge" id="bdGos">GOS 有线链路 (10.21.31.104): 检测中...</span>
      <span class="badge ok">Orin: 192.168.110.49 / 10.21.31.50</span>
    </div>
  </div>

  <div class="tabs">
    <div class="tab active" id="tab1" onclick="switchTab(1)">① 采集模式（双目同步采图 + 距离标尺）</div>
    <div class="tab" id="tab2" onclick="switchTab(2)">② 标定模式（红外棋盘格双目标定）</div>
    <div class="tab" id="tab3" onclick="switchTab(3)">③ 部署模式（实时双目 3D 测距 + 一键灭火）</div>
  </div>

  <div class="wrap">
    <!-- ==================== 1. 采集模式 ==================== -->
    <div class="mode-panel active" id="panel1">
      <!-- 采图核心操作栏（空格激活 + 距离标尺 + 保存路径） -->
      <div class="bar capture-bar" id="captureBar">
        <button class="btn btn-amber" id="btnArmSpace" onclick="toggleSpaceArm()">⌨️ 激活空格采图（当前：未激活）</button>
        <button class="btn btn-green" id="btnCaptureNow" onclick="triggerCapture()">📸 立即同步采图</button>
        <button class="btn btn-red" onclick="undoLast()">↩ 撤销上一组</button>

        <div class="grp" style="margin-left:6px;">
          <span>火源标尺距离：</span>
          <input id="inpDist" type="number" step="0.1" min="0.1" max="100" value="2.0" style="width:74px;font-weight:700;color:#fbbf24;" />
          <span>m</span>
          <button class="btn btn-xs" onclick="setDist(1.0)">1m</button>
          <button class="btn btn-xs" onclick="setDist(2.0)">2m</button>
          <button class="btn btn-xs" onclick="setDist(3.0)">3m</button>
          <button class="btn btn-xs" onclick="setDist(5.0)">5m</button>
          <button class="btn btn-xs" onclick="setDist(8.0)">8m</button>
          <button class="btn btn-xs" onclick="setDist(10.0)">10m</button>
          <button class="btn btn-xs" onclick="stepDist(-0.5)">-0.5</button>
          <button class="btn btn-xs" onclick="stepDist(0.5)">+0.5</button>
        </div>

        <div class="grp">
          <label style="cursor:pointer;display:flex;align-items:center;gap:4px;color:var(--text);">
            <input id="chkHasFire" type="checkbox" checked /> 有火源
          </label>
        </div>
        <div class="grp">
          <span>标签：</span>
          <input id="inpTag" type="text" placeholder="如 tunnel_fire" style="width:120px;" />
        </div>
      </div>

      <!-- 保存路径与画面显示设置 -->
      <div class="bar">
        <div class="grp" style="flex:1;min-width:340px;">
          <span id="lblSaveTarget">保存路径 (笔记本)：</span>
          <input id="inpSaveDir" type="text" value="D:\orin_detect_fire\dataset" style="flex:1;min-width:220px;font-family:Consolas,monospace;" />
          <label style="cursor:pointer;display:flex;align-items:center;gap:4px;white-space:nowrap;">
            <input id="chkGroupDist" type="checkbox" checked onchange="pushSettings()" /> 按距离建子目录
          </label>
          <button class="btn btn-primary" onclick="applySaveDir()">应用路径</button>
        </div>
        <div class="grp">
          <span>预览源：</span>
          <select id="selViewMode" onchange="pushSettings()">
            <option value="rtsp">RTSP 流畅预览 + 测温叠加</option>
            <option value="thermal_cmap">温度矩阵伪彩热图</option>
          </select>
        </div>
        <div class="grp">
          <span>色带：</span>
          <select id="selCmap" onchange="pushSettings()">
            <option value="inferno">铁红 (Inferno)</option>
            <option value="turbo">Turbo</option>
            <option value="jet">彩虹 (Jet)</option>
            <option value="hot">Hot</option>
            <option value="gray">白热</option>
          </select>
        </div>
        <div class="grp">
          <span>高温阈值：</span>
          <input id="rngThresh" type="range" min="30" max="500" step="5" value="80" oninput="onThreshSlide(this.value)" onchange="pushSettings()" />
          <b id="lblThresh" style="color:#fbbf24;font-family:Consolas,monospace;min-width:48px;">80°C</b>
        </div>
        <div class="grp">
          <span>量程：</span>
          <select id="selRange">
            <option value="automatic">automatic (0~650°C)</option>
            <option value="0~650">0~650°C</option>
            <option value="-20~150">-20~150°C</option>
          </select>
          <button class="btn btn-xs" onclick="applyRange()">切量程</button>
        </div>
      </div>

      <!-- 双路实时画面（左: .212 | 右: .211） -->
      <div class="cam-grid">
        <div class="cam-card" id="card_cam1">
          <div class="cam-hdr">
            <div class="cam-title"><span>左相机 (LEFT) · 10.21.31.212</span><span class="badge" id="cam1Range">--</span></div>
            <div class="cam-meta" id="cam1Meta">RTSP -- fps | TEMP -- Hz</div>
          </div>
          <div class="stage" id="stage_cam1" onmousemove="onHover(event,'cam1')" onmouseleave="hideTip('cam1')">
            <img id="img_cam1" src="/stream/cam1" alt="Left Camera (212)" />
            <div class="hover-tip" id="tip_cam1"></div>
          </div>
          <div class="stats-grid">
            <div class="stat"><div class="k">最高温 MAX</div><div class="v hot" id="cam1Max">--</div></div>
            <div class="stat"><div class="k">最低温 MIN</div><div class="v cold" id="cam1Min">--</div></div>
            <div class="stat"><div class="k">中心 / 均值</div><div class="v" id="cam1Avg">--</div></div>
            <div class="stat"><div class="k">最高温像素 (u,v)</div><div class="v" id="cam1Uv">--</div></div>
          </div>
        </div>

        <div class="cam-card" id="card_cam2">
          <div class="cam-hdr">
            <div class="cam-title"><span>右相机 (RIGHT) · 10.21.31.211</span><span class="badge" id="cam2Range">--</span></div>
            <div class="cam-meta" id="cam2Meta">RTSP -- fps | TEMP -- Hz</div>
          </div>
          <div class="stage" id="stage_cam2" onmousemove="onHover(event,'cam2')" onmouseleave="hideTip('cam2')">
            <img id="img_cam2" src="/stream/cam2" alt="Right Camera (211)" />
            <div class="hover-tip" id="tip_cam2"></div>
          </div>
          <div class="stats-grid">
            <div class="stat"><div class="k">最高温 MAX</div><div class="v hot" id="cam2Max">--</div></div>
            <div class="stat"><div class="k">最低温 MIN</div><div class="v cold" id="cam2Min">--</div></div>
            <div class="stat"><div class="k">中心 / 均值</div><div class="v" id="cam2Avg">--</div></div>
            <div class="stat"><div class="k">最高温像素 (u,v)</div><div class="v" id="cam2Uv">--</div></div>
          </div>
        </div>
      </div>

      <!-- 采集进度与记录表 -->
      <div class="dataset-panel">
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">
          <div>
            <b>📦 当前数据集统计：</b>
            <span id="dsTotal" style="color:#86efac;font-weight:700;">0 组</span>
            <span style="color:var(--muted);font-size:12px;margin-left:8px;">
              每次采图同时并发触发 Cam1 & Cam2 模式 A 同步抓拍：<code>cam1/2_p2p.jpg</code>（像素严格对齐原图）+ <code>cam1/2_temp_c.npy</code>（640×512 float32 摄氏度矩阵）+ <code>cam1/2_cmap.png</code> + <code>cam1/2_rtsp.png</code> + <code>meta.json</code> + <code>index.csv</code>
            </span>
          </div>
        </div>
        <div class="dist-pills" id="distPills"></div>
        <table class="tbl">
          <thead>
            <tr>
              <th>帧编号</th><th>标尺距离</th><th>有火</th><th>标签</th>
              <th>左相机(.212) Max</th><th>右相机(.211) Max</th><th>视差 Δu(左-右)</th><th>双目同步差</th>
            </tr>
          </thead>
          <tbody id="recentBody">
            <tr><td colspan="8" style="color:var(--muted);">（暂无采集记录：激活「空格采图」后按 Space 键或点「立即同步采图」）</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- ==================== 2. 标定模式（红外棋盘格双目标定） ==================== -->
    <div class="mode-panel" id="panel2">
      <div class="bar capture-bar" id="calibBar">
        <button class="btn btn-amber" id="btnCalibSpace" onclick="toggleCalibSpace()">⌨️ 激活空格采标定对（未激活）</button>
        <button class="btn btn-green" id="btnCalibCap" onclick="captureCalibPair()">📸 采集有效标定对</button>
        <button class="btn btn-primary" id="btnCalibRun" onclick="runStereoCalib()">🚀 开始双目标定</button>
        <button class="btn" onclick="deleteCalibPair('')">↩ 删上一对</button>
        <button class="btn btn-red" onclick="deleteCalibPair('__ALL__')">🗑 清空标定对</button>

        <div class="grp" style="margin-left:6px;">
          <span>内角点(列×行)：</span>
          <input id="calCols" type="number" min="3" max="30" value="7" style="width:58px;" onchange="pushCalibConfig()" />
          <span>×</span>
          <input id="calRows" type="number" min="3" max="30" value="5" style="width:58px;" onchange="pushCalibConfig()" />
        </div>
        <div class="grp">
          <span>单格边长：</span>
          <input id="calSqMm" type="number" step="0.5" min="1" max="500" value="30.0" style="width:70px;color:#fbbf24;font-weight:700;" onchange="pushCalibConfig()" />
          <span>mm</span>
        </div>
        <div class="grp">
          <span>检测源：</span>
          <select id="calSource" onchange="pushCalibConfig()">
            <option value="temp">原始温度矩阵 (无压缩/无OSD，推荐)</option>
            <option value="rtsp">RTSP 视频灰度</option>
          </select>
        </div>
        <div class="grp">
          <label style="cursor:pointer;display:flex;align-items:center;gap:4px;color:var(--text);">
            <input id="calClahe" type="checkbox" onchange="pushCalibConfig()" /> CLAHE 增强
          </label>
        </div>
      </div>

      <div class="bar" style="font-size:12.5px;color:var(--muted);justify-content:space-between;">
        <div>
          💡 <b>红外棋盘格标定提示</b>：内角点数 = 棋盘格方格数减 1（如 10×7 格填 <code>9 × 6</code>）。程序自动兼容「黑热 / 白热」极性；建议采集 <b>15–25 组</b>，覆盖画面<b>中心、四角、近/中/远距离</b>及左右/上下倾斜姿态。标定结果会自动同步保存到本机 <code>D:\orin_detect_fire\calib\</code>（<code>stereo_calib.json</code> + <code>stereo_calib.yaml</code>）。
        </div>
        <div style="display:flex;gap:8px;white-space:nowrap;">
          <span class="badge" id="bdCalLeft">左(.212): 检测中</span>
          <span class="badge" id="bdCalRight">右(.211): 检测中</span>
          <span class="badge ok" id="bdCalCount">已采: 0 对</span>
        </div>
      </div>

      <div class="cam-grid">
        <div class="cam-card" id="cal_card_cam1">
          <div class="cam-hdr">
            <div class="cam-title"><span>左相机 (LEFT · 10.21.31.212) · 实时角点检测</span></div>
            <div class="cam-meta" id="calMetaLeft">--</div>
          </div>
          <div class="stage">
            <img id="img_cal_cam1" src="" alt="Left Calib" />
          </div>
        </div>
        <div class="cam-card" id="cal_card_cam2">
          <div class="cam-hdr">
            <div class="cam-title"><span>右相机 (RIGHT · 10.21.31.211) · 实时角点检测</span></div>
            <div class="cam-meta" id="calMetaRight">--</div>
          </div>
          <div class="stage">
            <img id="img_cal_cam2" src="" alt="Right Calib" />
          </div>
        </div>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1.5fr;gap:14px;margin-top:12px;">
        <div class="dataset-panel" style="margin-top:0;">
          <div style="font-weight:700;margin-bottom:8px;">🗺️ 已采标定板视野覆盖分布（左目 640×512）</div>
          <canvas id="covCanvas" width="320" height="256" style="width:100%;max-width:380px;aspect-ratio:640/512;background:#080e1a;border:1px solid var(--border);border-radius:8px;display:block;"></canvas>
          <div style="margin-top:8px;max-height:140px;overflow:auto;">
            <table class="tbl">
              <thead><tr><th>标定对</th><th>检测算法</th><th>同步差</th><th>操作</th></tr></thead>
              <tbody id="calibPairsBody"><tr><td colspan="4" style="color:var(--muted);">（尚未采集有效标定对）</td></tr></tbody>
            </table>
          </div>
        </div>

        <div class="dataset-panel" style="margin-top:0;">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
            <b>📊 双目标定结果与极线校验</b>
            <span id="calTimeTag" style="font-size:12px;color:var(--muted);">尚未运行标定</span>
          </div>
          <div class="stats-grid" style="border:none;padding:0;margin-bottom:10px;grid-template-columns:repeat(5,1fr);">
            <div class="stat"><div class="k">左目 RMS</div><div class="v" id="resRmsL">--</div></div>
            <div class="stat"><div class="k">右目 RMS</div><div class="v" id="resRmsR">--</div></div>
            <div class="stat"><div class="k">双目联合 RMS</div><div class="v" id="resRmsSt">--</div></div>
            <div class="stat"><div class="k">实测基线</div><div class="v" style="color:#fbbf24;" id="resBase">--</div></div>
            <div class="stat"><div class="k">极线均差 |Δy|</div><div class="v" style="color:#86efac;" id="resEpi">--</div></div>
          </div>
          <div id="epiImgWrap" style="display:none;margin-bottom:10px;">
            <img id="epiImg" src="" style="width:100%;border-radius:8px;border:1px solid var(--border);display:block;" />
          </div>
          <pre id="calJsonOut" style="margin:0;background:#080e1a;border:1px solid var(--border);border-radius:8px;padding:8px;font-size:11.5px;color:#cbd5e1;max-height:190px;overflow:auto;font-family:Consolas,monospace;">采集 6 组以上（建议 15–25 组）有效标定对后，点击「🚀 开始双目标定」即可生成内参、外参、立体校正矩阵及极线校验图。</pre>
        </div>
      </div>
    </div>

    <!-- ==================== 3. 部署模式（实时双目 3D 测距 + 一键灭火） ==================== -->
    <div class="mode-panel" id="panel3">
      <!-- 拆分测试操作栏：一键火源定位（仅瞄准保持） + 一键灭火（仅激活电磁阀） -->
      <div class="bar" style="background:linear-gradient(90deg,#10203a 0%,#2a1015 50%,#151d33 100%);border-color:#7f1d1d;padding:12px 16px;justify-content:space-between;">
        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
          <button class="btn" id="btnDepLocate" onclick="onFireLocateClick()"
            style="min-width:176px;height:46px;font-size:16px;font-weight:900;letter-spacing:1px;border-radius:999px;background:linear-gradient(135deg,#2563eb,#1d4ed8);color:#fff;border:none;box-shadow:0 0 20px rgba(37,99,235,.45);">
            🎯 一键火源定位
          </button>
          <button class="btn" id="btnDepExtinguish" onclick="onFireValveClick()"
            style="min-width:168px;height:46px;font-size:16px;font-weight:900;letter-spacing:1px;border-radius:999px;background:linear-gradient(135deg,#ef4444,#b91c1c);color:#fff;border:none;box-shadow:0 0 22px rgba(239,68,68,.45);">
            🔥 一键灭火
          </button>
          <div>
            <div id="depFireStateLine" style="font-size:13.5px;font-weight:700;color:#fde68a;">待命：点击「🎯 一键火源定位」同步瞄准最高温火源并保持姿态；点击「🔥 一键灭火」单独激活电磁阀 (DO1)</div>
            <div style="font-size:12px;color:var(--muted);margin-top:3px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;">
              <span id="depAimBridgeTag">GOS 对准桥: 检测中...</span>
            </div>
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:8px;">
          <button class="btn btn-xs" onclick="toggleFireSettings()" style="padding:6px 12px;">⚙️ 瞄准与电磁开关设置</button>
        </div>
      </div>

      <!-- 远距离火源位姿（带朝向）→ GOS 导航接管 & 灭火完成返航联动条 -->
      <div class="bar" style="background:#0c172b;border-color:#1e3a5f;padding:9px 14px;justify-content:space-between;gap:10px;">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-size:12.5px;">
          <span style="font-weight:700;color:#60a5fa;">📡 远距离火源 → GOS 导航</span>
          <span id="gosFirePoseTag" style="font-family:Consolas,monospace;color:#cbd5e1;">机身系火源: -- | 1.2m停靠点: --</span>
          <span id="gosMissionTag" class="badge" style="background:#172554;color:#93c5fd;border-color:#1d4ed8;">GOS状态: 待命</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-primary btn-xs" onclick="sendFirePoseToGos()">📡 发送当前火源给 GOS</button>
          <button class="btn btn-green btn-xs" onclick="sendExtinguishDoneToGos()">✅ 灭火完成 · 通知 GOS</button>
          <button class="btn btn-xs" onclick="clearGosFireAlert()">🧹 清除火警</button>
        </div>
      </div>

      <!-- 折叠抽屉：电磁开关与 Yaw/Pitch 对准微调（默认收起） -->
      <div id="fireSettingsDrawer" style="display:none;background:#0d1527;border:1px solid var(--border);border-radius:10px;padding:12px 14px;margin-bottom:12px;">
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;">
          <div style="background:#091020;border:1px solid var(--border);border-radius:8px;padding:10px;">
            <div style="font-weight:700;color:#93c5fd;margin-bottom:8px;font-size:13px;">⚡ 网络电磁阀硬件配置（已接入智嵌物联 ZQWL-IO-1BNRC04）</div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;font-size:12px;color:var(--muted);margin-bottom:6px;">
              <span>协议：</span>
              <select id="solBackend" onchange="updateSolDrawerFields()">
                <option value="modbus_tcp">工业 Modbus TCP (ZQWL :1030)</option>
                <option value="dry_run">模拟空跑</option>
                <option value="tcp_raw">局域网 TCP 继电器</option>
                <option value="udp_raw">局域网 UDP 继电器</option>
                <option value="http_url">局域网 HTTP 开关</option>
              </select>
              <span>IP：</span><input id="solHost" type="text" value="192.168.1.253" style="width:115px;" />
              <span>端口：</span><input id="solPort" type="number" value="1030" style="width:62px;" />
              <span>激发：</span><input id="solPulse" type="number" step="0.2" value="2.0" style="width:54px;" /><span>s</span>
            </div>
            <div id="solModbusRow" style="display:none;gap:8px;flex-wrap:wrap;align-items:center;font-size:12px;color:var(--muted);margin-bottom:6px;">
              <span>UnitID：</span><input id="solUnit" type="number" value="1" style="width:52px;" />
              <span>线圈 Coil：</span><input id="solCoil" type="number" value="0" style="width:60px;" />
            </div>
            <div id="solRawRow" style="display:none;gap:8px;flex-wrap:wrap;align-items:center;font-size:12px;color:var(--muted);margin-bottom:6px;">
              <span>ON：</span><input id="solOn" type="text" value="11" style="width:92px;" />
              <span>OFF：</span><input id="solOff" type="text" value="21" style="width:92px;" />
              <label><input id="solHex" type="checkbox" /> HEX</label>
            </div>
            <div id="solHttpRow" style="display:none;gap:6px;flex-wrap:wrap;align-items:center;font-size:12px;color:var(--muted);margin-bottom:6px;">
              <span>ON URL：</span><input id="solOnUrl" type="text" style="width:190px;" />
              <span>OFF URL：</span><input id="solOffUrl" type="text" style="width:190px;" />
            </div>
            <div style="display:flex;gap:8px;align-items:center;margin-top:6px;">
              <button class="btn btn-primary btn-xs" onclick="saveSolenoidCfg()">💾 保存开关配置</button>
              <button class="btn btn-amber btn-xs" onclick="testSolenoidOnce()">⚡ 单独测试激发</button>
              <span id="solLastMsg" style="font-size:11.5px;color:#93c5fd;"></span>
            </div>
          </div>

          <div style="background:#091020;border:1px solid var(--border);border-radius:8px;padding:10px;">
            <div style="font-weight:700;color:#93c5fd;margin-bottom:8px;font-size:13px;">🎯 机器狗 Yaw / Pitch 自动对准微调（阈值与下方热源阈值同步）</div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;font-size:12px;color:var(--muted);margin-bottom:6px;">
              <span>水平容差：</span><input id="cTolX" type="number" value="24" style="width:52px;" /><span>px</span>
              <span>垂直容差：</span><input id="cTolY" type="number" value="22" style="width:52px;" /><span>px</span>
              <span>锁定：</span><input id="cHold" type="number" step="0.1" value="0.8" style="width:52px;" /><span>s</span>
              <span>通道：</span>
              <select id="cChannel">
                <option value="steer_dual">/STEER 双轴</option>
                <option value="nav_plus_steer">/NAV_CMD + /STEER</option>
              </select>
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;font-size:12px;color:var(--muted);margin-bottom:6px;">
              <span>Yaw Kp/Min/Max：</span>
              <input id="cKpYaw" type="number" step="0.05" value="0.85" style="width:52px;" />
              <input id="cMinYaw" type="number" step="0.02" value="0.22" style="width:52px;" />
              <input id="cMaxYaw" type="number" step="0.05" value="0.45" style="width:52px;" />
              <span>Pitch Kp/Ki/Max：</span>
              <input id="cKpPitch" type="number" step="0.05" value="0.90" style="width:52px;" />
              <input id="cKiPitch" type="number" step="0.05" value="0.80" style="width:52px;" />
              <input id="cMaxPitch" type="number" step="0.05" value="0.85" style="width:52px;" />
            </div>
            <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:center;font-size:12px;color:var(--text);">
              <label style="cursor:pointer;"><input id="cInvYaw" type="checkbox" /> 反转 Yaw</label>
              <label style="cursor:pointer;"><input id="cInvPitch" type="checkbox" /> 反转 Pitch</label>
              <label style="cursor:pointer;color:#fcd34d;"><input id="cDryrun" type="checkbox" /> 模拟空跑（不动狗）</label>
              <button class="btn btn-primary btn-xs" onclick="saveFireAimCfg()">💾 保存对准参数</button>
            </div>
          </div>
        </div>
      </div>

      <!-- 参数与匹配控制栏 -->
      <div class="bar capture-bar">
        <div class="grp">
          <span>匹配算法：</span>
          <select id="depMode" onchange="pushDeployConfig()">
            <option value="max_peak" selected>全图最高温点匹配（默认 · 最高温火源）</option>
            <option value="ncc_rectified">极线热图块互相关 NCC（远近均稳）</option>
            <option value="hotspot_centroid">连通高温质心匹配（多目标火点）</option>
          </select>
        </div>
        <div class="grp">
          <span>火源触发阈值：</span>
          <input id="depThresh" type="number" min="15" max="650" step="1" value="80"
            style="width:72px;color:#fbbf24;font-weight:700;font-family:Consolas,monospace;"
            onchange="applyDepThresh()" onkeydown="if(event.key==='Enter'){applyDepThresh();}" />
          <span style="color:#fbbf24;font-weight:700;">°C</span>
          <button class="btn btn-primary btn-xs" onclick="applyDepThresh()">应用</button>
          <button class="btn btn-xs" onclick="setDepThresh(50)">50°C</button>
          <button class="btn btn-xs" onclick="setDepThresh(80)">80°C</button>
          <button class="btn btn-xs" onclick="setDepThresh(120)">120°C</button>
          <button class="btn btn-xs" onclick="setDepThresh(150)">150°C</button>
        </div>
        <div class="grp">
          <span>最小面积：</span>
          <input id="depMinArea" type="number" min="1" max="2000" value="3" style="width:58px;" onchange="pushDeployConfig()" />
          <span>px</span>
        </div>
        <div class="grp">
          <span>极线容差：</span>
          <input id="depMaxDy" type="number" min="1" max="30" step="1" value="10" style="width:54px;" onchange="pushDeployConfig()" />
          <span>px</span>
        </div>
        <div class="grp">
          <span>画面：</span>
          <select id="depView" onchange="pushDeployConfig()">
            <option value="thermal_cmap">原始温度伪彩（像素严格对齐）</option>
            <option value="rtsp">RTSP 实时画面叠加</option>
          </select>
        </div>
        <div class="grp">
          <label style="cursor:pointer;display:flex;align-items:center;gap:4px;color:var(--text);">
            <input id="depSmooth" type="checkbox" checked onchange="pushDeployConfig()" /> 时域平滑
          </label>
        </div>
        <div class="grp">
          <label style="cursor:pointer;display:flex;align-items:center;gap:4px;color:#86efac;">
            <input id="depGosPush" type="checkbox" onchange="pushDeployConfig()" /> 推送坐标至 GOS (.104:9100)
          </label>
        </div>
      </div>

      <!-- 双目实时 3D 测距叠加画面 -->
      <div class="cam-grid">
        <div class="cam-card">
          <div class="cam-hdr">
            <div class="cam-title"><span>左相机 (LEFT · 10.21.31.212) · 3D 测距叠加</span></div>
            <div class="cam-meta" id="depMetaLeft">--</div>
          </div>
          <div class="stage">
            <img id="img_dep_cam1" src="" alt="Left Deploy" />
          </div>
        </div>
        <div class="cam-card">
          <div class="cam-hdr">
            <div class="cam-title"><span>右相机 (RIGHT · 10.21.31.211) · 3D 测距叠加</span></div>
            <div class="cam-meta" id="depMetaRight">--</div>
          </div>
          <div class="stage">
            <img id="img_dep_cam2" src="" alt="Right Deploy" />
          </div>
        </div>
      </div>
    </div>
  </div>

  <div id="toast"></div>

<script>
let currentTab = 1;
let spaceArmed = false;
let calibSpaceArmed = false;
let captureBusy = false;
let calibBusy = false;
let initialized = false;
let calibInitialized = false;
let deployInitialized = false;
let fireCtrlInitialized = false;
let fireExtinguishActive = false;
let lastDeployResult = null;
let toastTimer = null;
const WIN_SAVER_URL = "http://127.0.0.1:8096";
let winSaverOnline = false;
let winSaverDir = "D:\\orin_detect_fire\\dataset";

function toast(msg, isErr=false) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.background = isErr ? "#b91c1c" : "#15803d";
  el.style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.style.display = "none", 2600);
}

function switchTab(n) {
  currentTab = n;
  for (const i of [1, 2, 3]) {
    document.getElementById(`tab${i}`).classList.toggle("active", i === n);
    document.getElementById(`panel${i}`).classList.toggle("active", i === n);
  }
  if (n !== 1 && spaceArmed) toggleSpaceArm(false);
  if (n !== 2 && calibSpaceArmed) toggleCalibSpace(false);

  // Pause Tab 1 MJPEG streams whenever viewing Tab 2 or Tab 3 (prevents 4x concurrent Wi-Fi streams!)
  const c1 = document.getElementById("img_cam1");
  const c2 = document.getElementById("img_cam2");
  if (n === 1) {
    if (!c1.src || !c1.src.includes("/stream/cam1")) c1.src = "/stream/cam1?_t=" + Date.now();
    if (!c2.src || !c2.src.includes("/stream/cam2")) c2.src = "/stream/cam2?_t=" + Date.now();
  } else {
    c1.src = "";
    c2.src = "";
  }

  // Enable/disable live chessboard detection & calib MJPEG streams only when Tab 2 is open
  const isCal = (n === 2);
  postJson("/api/calib/config", {preview_active: isCal}).catch(() => {});
  const i1 = document.getElementById("img_cal_cam1");
  const i2 = document.getElementById("img_cal_cam2");
  if (isCal) {
    i1.src = "/stream_calib/cam1?_t=" + Date.now();
    i2.src = "/stream_calib/cam2?_t=" + Date.now();
  } else {
    i1.src = "";
    i2.src = "";
  }

  // Enable/disable Tab 3 live stereo 3D ranging & deploy MJPEG streams only when Tab 3 is open
  const isDep = (n === 3);
  postJson("/api/deploy/config", {active: isDep}).catch(() => {});
  const d1 = document.getElementById("img_dep_cam1");
  const d2 = document.getElementById("img_dep_cam2");
  if (isDep) {
    d1.src = "/stream_deploy/cam1?_t=" + Date.now();
    d2.src = "/stream_deploy/cam2?_t=" + Date.now();
  } else {
    d1.src = "";
    d2.src = "";
  }
}

function onDepThreshSlide(val) {
  const lbl = document.getElementById("lblDepThresh");
  if (lbl) lbl.textContent = `${val}°C`;
}

async function applyDepThresh() {
  const el = document.getElementById("depThresh");
  let v = parseFloat(el.value);
  if (!Number.isFinite(v)) v = 80;
  v = Math.max(15, Math.min(650, v));
  el.value = v;
  await pushDeployConfig();
  toast(`✅ 火源触发/检测阈值已设为 ${v}°C`);
}

function setDepThresh(val) {
  document.getElementById("depThresh").value = val;
  applyDepThresh();
}

function toggleFireSettings() {
  const el = document.getElementById("fireSettingsDrawer");
  el.style.display = (el.style.display === "none" || !el.style.display) ? "block" : "none";
}

function updateSolDrawerFields() {
  const b = document.getElementById("solBackend").value;
  document.getElementById("solModbusRow").style.display = (b === "modbus_tcp") ? "flex" : "none";
  document.getElementById("solRawRow").style.display = (b === "tcp_raw" || b === "udp_raw") ? "flex" : "none";
  document.getElementById("solHttpRow").style.display = (b === "http_url") ? "flex" : "none";
}

async function onFireLocateClick() {
  if (fireExtinguishActive) {
    const res = await postJson("/api/fire/abort", {reason: "界面手动停止定位"});
    if (res.ok) toast("🛑 已停止火源定位并恢复原姿态");
  } else {
    const res = await postJson("/api/fire/locate", {});
    if (res.ok) {
      toast("🎯 已启动火源定位（仅瞄准并保持姿态，不自动触发电磁阀）");
    } else {
      toast(`⚠️ ${res.error || "无法启动定位"}`, true);
    }
  }
  pollStatus();
}

async function onFireValveClick() {
  const res = await postJson("/api/fire/solenoid/trigger", {});
  toast(res.message || res.error || "电磁阀指令已发送", !res.ok);
  pollStatus();
}

async function sendFirePoseToGos() {
  const res = await postJson("/api/fire/gos_send_target", {});
  if (res.ok) {
    const fb = res.payload && res.payload.fire_base;
    const fw = res.payload && res.payload.fire_world;
    const wTxt = fw ? ` | 地图(${fw.x},${fw.y},朝向${fw.yaw_deg}°)` : "";
    toast(`📡 已发火源位姿给 GOS：机身(${fb.x},${fb.y},朝向${fb.yaw_deg}°)${wTxt}`);
  } else {
    toast(`⚠️ ${res.error || "发送失败"}`, true);
  }
  pollStatus();
}

async function sendExtinguishDoneToGos() {
  const res = await postJson("/api/fire/gos_extinguish_done", {});
  if (res.ok) {
    toast("✅ 已发送灭火完成信号给 GOS（请在 M20 控制台确认返航）");
  } else {
    toast(`⚠️ ${res.error || "发送失败"}`, true);
  }
  pollStatus();
}

async function clearGosFireAlert() {
  const res = await postJson("/api/fire/gos_clear_alert", {});
  if (res.ok) toast("🧹 已清除火警状态");
  pollStatus();
}

async function saveSolenoidCfg() {
  const res = await postJson("/api/fire/solenoid/config", {
    backend: document.getElementById("solBackend").value,
    host: document.getElementById("solHost").value,
    port: parseInt(document.getElementById("solPort").value || "502", 10),
    pulse_sec: parseFloat(document.getElementById("solPulse").value || "2.0"),
    unit_id: parseInt(document.getElementById("solUnit").value || "1", 10),
    coil_addr: parseInt(document.getElementById("solCoil").value || "0", 10),
    on_payload: document.getElementById("solOn").value,
    off_payload: document.getElementById("solOff").value,
    payload_hex: document.getElementById("solHex").checked,
    on_url: document.getElementById("solOnUrl").value,
    off_url: document.getElementById("solOffUrl").value,
  });
  if (res.ok) toast("✅ 电磁开关配置已保存");
  else toast(`❌ ${res.error}`, true);
}

async function testSolenoidOnce() {
  const res = await postJson("/api/fire/solenoid/test", {});
  toast(res.message || res.error || "测试完成", !res.ok);
}

async function saveFireAimCfg() {
  const thresh = parseFloat(document.getElementById("depThresh").value || "80");
  const res = await postJson("/api/fire/config", {
    min_fire_temp_c: thresh,
    tol_x_px: parseFloat(document.getElementById("cTolX").value || "24"),
    tol_y_px: parseFloat(document.getElementById("cTolY").value || "22"),
    lock_hold_sec: parseFloat(document.getElementById("cHold").value || "0.8"),
    kp_yaw: parseFloat(document.getElementById("cKpYaw").value || "0.85"),
    min_yaw: parseFloat(document.getElementById("cMinYaw").value || "0.22"),
    max_yaw: parseFloat(document.getElementById("cMaxYaw").value || "0.45"),
    kp_pitch: parseFloat(document.getElementById("cKpPitch").value || "0.90"),
    ki_pitch: parseFloat(document.getElementById("cKiPitch").value || "0.80"),
    max_pitch: parseFloat(document.getElementById("cMaxPitch").value || "0.85"),
    channel: document.getElementById("cChannel").value,
    invert_yaw: document.getElementById("cInvYaw").checked,
    invert_pitch: document.getElementById("cInvPitch").checked,
    dryrun: document.getElementById("cDryrun").checked,
  });
  if (res.ok) toast("✅ 自动对准参数已保存");
  else toast(`❌ ${res.error}`, true);
}

function renderFireCtrlStatus(fc) {
  if (!fc) return;
  fireExtinguishActive = !!fc.active;

  if (!fireCtrlInitialized && fc.config && fc.solenoid && fc.solenoid.config) {
    fireCtrlInitialized = true;
    const c = fc.config;
    document.getElementById("cTolX").value = c.tol_x_px;
    document.getElementById("cTolY").value = c.tol_y_px;
    document.getElementById("cHold").value = c.lock_hold_sec;
    document.getElementById("cKpYaw").value = c.kp_yaw;
    document.getElementById("cMinYaw").value = c.min_yaw;
    document.getElementById("cMaxYaw").value = c.max_yaw;
    document.getElementById("cKpPitch").value = c.kp_pitch ?? 0.90;
    document.getElementById("cKiPitch").value = c.ki_pitch ?? 0.80;
    document.getElementById("cMaxPitch").value = c.max_pitch ?? 0.85;
    document.getElementById("cChannel").value = c.channel;
    document.getElementById("cInvYaw").checked = !!c.invert_yaw;
    document.getElementById("cInvPitch").checked = !!c.invert_pitch;
    document.getElementById("cDryrun").checked = !!c.dryrun;

    const sc = fc.solenoid.config;
    document.getElementById("solBackend").value = sc.backend;
    document.getElementById("solHost").value = sc.host;
    document.getElementById("solPort").value = sc.port;
    document.getElementById("solPulse").value = sc.pulse_sec;
    document.getElementById("solUnit").value = sc.unit_id;
    document.getElementById("solCoil").value = sc.coil_addr;
    document.getElementById("solOn").value = sc.on_payload;
    document.getElementById("solOff").value = sc.off_payload;
    document.getElementById("solHex").checked = !!sc.payload_hex;
    document.getElementById("solOnUrl").value = sc.on_url;
    document.getElementById("solOffUrl").value = sc.off_url;
    updateSolDrawerFields();
  }

  const btnLoc = document.getElementById("btnDepLocate");
  if (btnLoc) {
    if (fireExtinguishActive) {
      btnLoc.textContent = (fc.state === "HOLDING") ? "🛑 停止定位并恢复原姿态" : "🛑 停止定位";
      btnLoc.style.background = (fc.state === "HOLDING")
        ? "linear-gradient(135deg,#16a34a,#15803d)"
        : "linear-gradient(135deg,#f59e0b,#b45309)";
    } else {
      btnLoc.textContent = "🎯 一键火源定位";
      btnLoc.style.background = "linear-gradient(135deg,#2563eb,#1d4ed8)";
    }
  }

  const sol = fc.solenoid || {};
  const btnValve = document.getElementById("btnDepExtinguish");
  if (btnValve) {
    if (sol.energized) {
      btnValve.textContent = "⚡ 电磁阀激发中 (点此关闭)";
      btnValve.style.background = "linear-gradient(135deg,#f97316,#dc2626)";
    } else {
      btnValve.textContent = "🔥 一键灭火";
      btnValve.style.background = "linear-gradient(135deg,#ef4444,#b91c1c)";
    }
  }

  const sl = document.getElementById("depFireStateLine");
  sl.textContent = fc.status_msg || "待命";
  sl.style.color = (fc.state === "HOLDING" || fc.state === "DONE") ? "#86efac" : (fc.state === "FIRING" ? "#fb7185" : (fc.state === "ABORTED" || fc.state === "ERROR" ? "#fca5a5" : "#fde68a"));

  const gt = fc.gos_telem || {};
  const bTag = document.getElementById("depAimBridgeTag");
  if (fc.gos_bridge_online) {
    bTag.innerHTML = gt.hes_active
      ? `<b style="color:#fca5a5;">GOS 对准桥: 实体急停按下</b>`
      : (gt.is_rl_ready
        ? `<b style="color:#86efac;">GOS 对准桥: 就绪 RL(17) (Pitch=${(gt.imu_rpy_deg||[0,0])[1]}°)</b>`
        : `<b style="color:#fbbf24;">GOS 对准桥: 在线 (状态=${gt.motion_state}，需站立 RL17)</b>`);
  } else {
    bTag.innerHTML = `<b style="color:#fca5a5;">GOS 对准桥 (:9110): 未连接</b>`;
  }

  document.getElementById("solLastMsg").textContent = sol.last_error || sol.last_result || "";
}

function renderGosFireHandoff(gos) {
  if (!gos) return;
  const poseEl = document.getElementById("gosFirePoseTag");
  const mEl = document.getElementById("gosMissionTag");
  if (!poseEl || !mEl) return;
  const pl = gos.last_payload || {};
  const fb = pl.fire_base;
  const sb = pl.standoff_base;
  const fw = pl.fire_world;
  if (fb && pl.detected) {
    let txt = `机身火源(${fb.x.toFixed(2)}, ${fb.y.toFixed(2)}, ${fb.z.toFixed(2)}m | 朝向 ${fb.yaw_deg >= 0 ? '+' : ''}${fb.yaw_deg.toFixed(1)}°)`;
    if (sb) txt += ` → 1.2m点(${sb.x.toFixed(2)}, ${sb.y.toFixed(2)}m)`;
    if (fw) txt += ` | 地图(${fw.x.toFixed(2)}, ${fw.y.toFixed(2)}m, ${fw.yaw_deg.toFixed(1)}°)`;
    poseEl.textContent = txt;
    poseEl.style.color = pl.confirmed ? "#86efac" : "#fde68a";
  } else {
    poseEl.textContent = `机身系火源: 待检测（需 ③ 部署模式双目锁定 ≥ 阈值） | 已发 ${gos.sent_count || 0} 包`;
    poseEl.style.color = "#94a3b8";
  }

  const fmObj = (gos.gos_mission_status && gos.gos_mission_status.fire_mission) ? gos.gos_mission_status.fire_mission : (gos.gos_mission_status || {});
  const ms = fmObj.state || "";
  if (gos.gos_arrived || ms === "ARRIVED_FIRE") {
    mEl.textContent = "✅ GOS 已抵近 1.2m 灭火点（可点火源定位/灭火）";
    mEl.style.background = "#14532d";
    mEl.style.color = "#86efac";
    mEl.style.borderColor = "#22c55e";
  } else if (ms === "COARSE_LOCKING") {
    mEl.textContent = "🛑 GOS 已急停 · 静止采样锁定火源中 (2.5s)...";
    mEl.style.background = "#7c2d12";
    mEl.style.color = "#fed7aa";
    mEl.style.borderColor = "#f97316";
  } else if (ms === "REFOCUSING") {
    mEl.textContent = "🔍 GOS 已至 2.5m · 二次静止复测锁定中 (2.5s)...";
    mEl.style.background = "#713f12";
    mEl.style.color = "#fef08a";
    mEl.style.borderColor = "#eab308";
  } else if (ms === "APPROACHING_FIRE") {
    mEl.textContent = "🚨 GOS 正避障前往灭火点...";
    mEl.style.background = "#7f1d1d";
    mEl.style.color = "#fecaca";
    mEl.style.borderColor = "#ef4444";
  } else if (ms === "EXTINGUISHED_WAIT_RETURN" || gos.extinguish_done_sent) {
    mEl.textContent = "✅ 已通知灭火完成 · 等 GOS 人工确认返航";
    mEl.style.background = "#1e3a8a";
    mEl.style.color = "#bfdbfe";
    mEl.style.borderColor = "#3b82f6";
  } else if (ms === "RETURNING") {
    mEl.textContent = "🔄 GOS 正在换向返航中";
    mEl.style.background = "#3b0764";
    mEl.style.color = "#e9d5ff";
    mEl.style.borderColor = "#a855f7";
  } else {
    mEl.textContent = gos.editor_online ? `GOS 导航在线 (${ms || "PATROL/IDLE"})` : (gos.reachable ? "GOS 在线 (8088未启)" : "GOS 离线");
    mEl.style.background = "#172554";
    mEl.style.color = "#93c5fd";
    mEl.style.borderColor = "#1d4ed8";
  }
}

window.addEventListener("keydown", (ev) => {
  if (currentTab === 3 && (fireExtinguishActive || (document.getElementById("btnDepExtinguish") && document.getElementById("btnDepExtinguish").textContent.includes("激发中"))) && (ev.code === "Space" || ev.code === "Escape")) {
    ev.preventDefault();
    postJson("/api/fire/abort", {reason: "快捷键急停"});
    toast("🛑 快捷键急停已触发（定位与电磁阀均已关闭）！");
  }
});

async function pushDeployConfig() {
  const res = await postJson("/api/deploy/config", {
    active: (currentTab === 3),
    mode: document.getElementById("depMode").value,
    thresh_c: parseFloat(document.getElementById("depThresh").value || "80"),
    min_area_px: parseInt(document.getElementById("depMinArea").value || "3", 10),
    max_epi_dy: parseFloat(document.getElementById("depMaxDy").value || "10"),
    view: document.getElementById("depView").value,
    smooth_alpha: document.getElementById("depSmooth").checked ? 0.45 : 0.0,
    gos_push: document.getElementById("depGosPush").checked,
  });
  if (res && res.deploy) renderDeployStatus(res.deploy);
}

function renderDeployStatus(dep) {
  if (!dep) return;
  if (!deployInitialized) {
    deployInitialized = true;
    document.getElementById("depMode").value = dep.mode || "max_peak";
    document.getElementById("depThresh").value = dep.thresh_c ?? 80;
    document.getElementById("depMinArea").value = dep.min_area_px ?? 3;
    document.getElementById("depMaxDy").value = dep.max_epi_dy ?? 10;
    document.getElementById("depView").value = dep.view || "thermal_cmap";
    document.getElementById("depSmooth").checked = (dep.smooth_alpha || 0) > 0;
    document.getElementById("depGosPush").checked = !!dep.gos_push;
  }

  const res = dep.result || {};
  lastDeployResult = res;
  const p = res.primary;
  if (p) {
    document.getElementById("depMetaLeft").textContent = `左质心 (${p.left_uv[0]}, ${p.left_uv[1]}) | ${p.temp_left_c}°C | Z=${p.xyz_m[2].toFixed(2)}m`;
    document.getElementById("depMetaRight").textContent = `右质心 (${p.right_uv[0]}, ${p.right_uv[1]}) | ${p.temp_right_c}°C | Z=${p.xyz_m[2].toFixed(2)}m`;
  } else {
    const dg = res.diag || {};
    document.getElementById("depMetaLeft").textContent = dg.left_max_c != null ? `左最高温 ${dg.left_max_c}°C` : "--";
    document.getElementById("depMetaRight").textContent = dg.right_max_c != null ? `右最高温 ${dg.right_max_c}°C` : "--";
  }
}

function toggleCalibSpace(forceVal) {
  calibSpaceArmed = (typeof forceVal === "boolean") ? forceVal : !calibSpaceArmed;
  const btn = document.getElementById("btnCalibSpace");
  const bar = document.getElementById("calibBar");
  if (calibSpaceArmed) {
    btn.textContent = "⌨️ 空格采标定对已激活（按 Space 采对）";
    btn.className = "btn btn-green";
    bar.classList.add("space-armed");
    if (document.activeElement && ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) {
      document.activeElement.blur();
    }
    toast("空格采标定对已激活！左右画面出现绿色角点框后按 Space 键即可采集");
  } else {
    btn.textContent = "⌨️ 激活空格采标定对（未激活）";
    btn.className = "btn btn-amber";
    bar.classList.remove("space-armed");
  }
}

async function pushCalibConfig() {
  await postJson("/api/calib/config", {
    cols: parseInt(document.getElementById("calCols").value || "7", 10),
    rows: parseInt(document.getElementById("calRows").value || "5", 10),
    square_mm: parseFloat(document.getElementById("calSqMm").value || "30"),
    source: document.getElementById("calSource").value,
    use_clahe: document.getElementById("calClahe").checked,
    preview_active: (currentTab === 2),
  });
}

async function captureCalibPair() {
  if (calibBusy) return;
  calibBusy = true;
  const btn = document.getElementById("btnCalibCap");
  btn.disabled = true;
  btn.textContent = "⏳ 同步抓拍检测角点...";
  try {
    const res = await postJson("/api/calib/capture", {});
    if (res.ok) {
      for (const id of ["cal_card_cam1", "cal_card_cam2"]) {
        const el = document.getElementById(id);
        el.classList.add("flash");
        setTimeout(() => el.classList.remove("flash"), 280);
      }
      renderCalibStatus(res.calib);
      if (winSaverOnline && res.download_zip_path) {
        const url = `${window.location.origin}${res.download_zip_path}`;
        postJson(`${WIN_SAVER_URL}/save_zip`, {
          orin_zip_url: url,
          target_dir: `D:\\orin_detect_fire\\calib_data\\session_01\\${res.pair_id}`,
        }).catch(() => {});
      }
      toast(`✅ 有效标定对 ${res.pair_id} 已收录（同步差 ${res.sync_skew_ms}ms，共 ${res.calib.pairs.length} 对）`);
    } else {
      toast(`⚠️ ${res.error}`, true);
    }
  } catch (e) {
    toast(`❌ 采对异常: ${e}`, true);
  } finally {
    calibBusy = false;
    btn.disabled = false;
    btn.textContent = "📸 采集有效标定对";
  }
}

async function deleteCalibPair(pid) {
  if (pid === "__ALL__" && !confirm("确认清空本次会话的全部标定图像对？")) return;
  const res = await postJson("/api/calib/delete", {pair_id: pid});
  if (res.ok) {
    renderCalibStatus(res.calib);
    toast(`已删除标定对：${res.removed}`);
  } else {
    toast(res.error || "删除失败", true);
  }
}

async function runStereoCalib() {
  if (calibBusy) return;
  calibBusy = true;
  const btn = document.getElementById("btnCalibRun");
  btn.disabled = true;
  btn.textContent = "⏳ 双目标定计算中...";
  try {
    const res = await postJson("/api/calib/run", {});
    if (res.ok) {
      renderCalibStatus(res.calib);
      document.getElementById("epiImg").src = "/api/calib/epipolar.png?_t=" + Date.now();
      document.getElementById("epiImgWrap").style.display = "block";
      if (winSaverOnline && res.download_calib_zip) {
        const wres = await postJson(`${WIN_SAVER_URL}/save_zip`, {
          orin_zip_url: `${window.location.origin}${res.download_calib_zip}`,
          target_dir: "D:\\orin_detect_fire\\calib",
        });
        toast(`🎉 双目标定完成！RMS=${res.rms_stereo_px}px | 基线=${res.baseline_mm}mm | 已同步至 D:\\orin_detect_fire\\calib`);
      } else {
        toast(`🎉 双目标定完成！RMS=${res.rms_stereo_px}px | 基线=${res.baseline_mm}mm`);
      }
    } else {
      toast(`❌ ${res.error}`, true);
    }
  } catch (e) {
    toast(`❌ 标定异常: ${e}`, true);
  } finally {
    calibBusy = false;
    btn.disabled = false;
    btn.textContent = "🚀 开始双目标定";
  }
}

function renderCalibStatus(cal) {
  if (!cal) return;
  if (!calibInitialized) {
    calibInitialized = true;
    document.getElementById("calCols").value = cal.cols;
    document.getElementById("calRows").value = cal.rows;
    document.getElementById("calSqMm").value = cal.square_mm;
    document.getElementById("calSource").value = cal.source;
    document.getElementById("calClahe").checked = !!cal.use_clahe;
  }
  const lOk = cal.live && cal.live.cam1 && cal.live.cam1.ok;
  const rOk = cal.live && cal.live.cam2 && cal.live.cam2.ok;
  const bdL = document.getElementById("bdCalLeft");
  const bdR = document.getElementById("bdCalRight");
  bdL.textContent = lOk ? `左(.212): ✅ 角点已检出 (${cal.live.cam1.method})` : "左(.212): 未检出";
  bdL.className = "badge " + (lOk ? "ok" : "warn");
  bdR.textContent = rOk ? `右(.211): ✅ 角点已检出 (${cal.live.cam2.method})` : "右(.211): 未检出";
  bdR.className = "badge " + (rOk ? "ok" : "warn");
  document.getElementById("calMetaLeft").textContent = lOk ? `✅ ${cal.cols}×${cal.rows} (${cal.live.cam1.method})` : "等待棋盘格...";
  document.getElementById("calMetaRight").textContent = rOk ? `✅ ${cal.cols}×${cal.rows} (${cal.live.cam2.method})` : "等待棋盘格...";

  const pairs = cal.pairs || [];
  document.getElementById("bdCalCount").textContent = `已采: ${pairs.length} 对`;

  // Draw coverage map on 320x256 canvas
  const cv = document.getElementById("covCanvas");
  if (cv) {
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.strokeStyle = "#1e2e4d";
    ctx.lineWidth = 1;
    for (let x = 80; x < 320; x += 80) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 256); ctx.stroke(); }
    for (let y = 64; y < 256; y += 64) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(320, y); ctx.stroke(); }
    pairs.forEach((p, idx) => {
      const b = p.left_bounds;
      if (!b || b.length < 4) return;
      ctx.fillStyle = "rgba(34,197,94,0.18)";
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 1.2;
      ctx.fillRect(b[0] * 0.5, b[1] * 0.5, (b[2] - b[0]) * 0.5, (b[3] - b[1]) * 0.5);
      ctx.strokeRect(b[0] * 0.5, b[1] * 0.5, (b[2] - b[0]) * 0.5, (b[3] - b[1]) * 0.5);
    });
  }

  const tb = document.getElementById("calibPairsBody");
  tb.innerHTML = pairs.length
    ? [...pairs].reverse().map(p => `<tr>
        <td>${p.pair_id}</td>
        <td>${p.methods ? `${p.methods.cam1}/${p.methods.cam2}` : "-"}</td>
        <td>${p.sync_skew_ms != null ? p.sync_skew_ms + "ms" : "-"}</td>
        <td><button class="btn btn-xs" onclick="deleteCalibPair('${p.pair_id}')">删</button></td>
      </tr>`).join("")
    : `<tr><td colspan="4" style="color:var(--muted);">（尚未采集有效标定对）</td></tr>`;

  const res = cal.result;
  if (res && res.ok) {
    document.getElementById("calTimeTag").textContent = `最近标定: ${res.calibrated_at}（用 ${res.pairs_used}/${res.pairs_scanned} 对）`;
    document.getElementById("resRmsL").textContent = `${res.rms_left_px} px`;
    document.getElementById("resRmsR").textContent = `${res.rms_right_px} px`;
    document.getElementById("resRmsSt").textContent = `${res.rms_stereo_px} px`;
    document.getElementById("resBase").textContent = `${res.baseline_mm} mm`;
    document.getElementById("resEpi").textContent = `${res.epipolar_mean_dy_px} px`;
    const epiWrap = document.getElementById("epiImgWrap");
    if (epiWrap.style.display === "none") {
      document.getElementById("epiImg").src = "/api/calib/epipolar.png?_t=" + Date.now();
      epiWrap.style.display = "block";
    }
    document.getElementById("calJsonOut").textContent = JSON.stringify({
      baseline_mm: res.baseline_mm,
      left_fov_deg: res.left_fov_deg,
      rms_left_px: res.rms_left_px,
      rms_right_px: res.rms_right_px,
      rms_stereo_px: res.rms_stereo_px,
      epipolar_mean_dy_px: res.epipolar_mean_dy_px,
      epipolar_max_dy_px: res.epipolar_max_dy_px,
      dropped_outliers: res.dropped_outliers,
      K_left: res.K_left,
      D_left: res.D_left,
      K_right: res.K_right,
      D_right: res.D_right,
      T_mm: res.T_mm,
    }, null, 2);
  }
}

function toggleSpaceArm(forceVal) {
  spaceArmed = (typeof forceVal === "boolean") ? forceVal : !spaceArmed;
  const btn = document.getElementById("btnArmSpace");
  const bar = document.getElementById("captureBar");
  if (spaceArmed) {
    btn.textContent = "⌨️ 空格采图已激活（按 Space 采图 · 点击关闭）";
    btn.className = "btn btn-green";
    bar.classList.add("space-armed");
    if (document.activeElement && ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) {
      document.activeElement.blur();
    }
    toast("空格采图已激活！现在每按一次 Space 键就会同步采集双目原图 + 温度矩阵");
  } else {
    btn.textContent = "⌨️ 激活空格采图（当前：未激活）";
    btn.className = "btn btn-amber";
    bar.classList.remove("space-armed");
  }
}

document.addEventListener("keydown", (ev) => {
  if (ev.code !== "Space") return;
  const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toUpperCase() : "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if (currentTab === 1 && spaceArmed) {
    ev.preventDefault();
    if (!ev.repeat) triggerCapture();
  } else if (currentTab === 2 && calibSpaceArmed) {
    ev.preventDefault();
    if (!ev.repeat) captureCalibPair();
  }
});

function setDist(v) {
  document.getElementById("inpDist").value = Number(v).toFixed(1);
}
function stepDist(delta) {
  const cur = parseFloat(document.getElementById("inpDist").value || "2.0");
  const nxt = Math.max(0.1, Math.round((cur + delta) * 10) / 10);
  document.getElementById("inpDist").value = nxt.toFixed(1);
}
function onThreshSlide(v) {
  document.getElementById("lblThresh").textContent = `${v}°C`;
}

async function postJson(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body || {}),
  });
  return await r.json();
}

async function pushSettings() {
  await postJson("/api/settings", {
    view_mode: document.getElementById("selViewMode").value,
    colormap: document.getElementById("selCmap").value,
    fire_thresh_c: parseFloat(document.getElementById("rngThresh").value),
    group_by_distance: document.getElementById("chkGroupDist").checked,
  });
}

async function applySaveDir() {
  const dir = document.getElementById("inpSaveDir").value.trim();
  if (winSaverOnline && (/^[A-Za-z]:[\\/]/.test(dir) || !dir.startsWith("/"))) {
    try {
      const res = await postJson(`${WIN_SAVER_URL}/set_dir`, {save_dir: dir});
      if (res.ok) {
        winSaverDir = res.save_dir;
        document.getElementById("inpSaveDir").value = res.save_dir;
        renderDatasetStats(res.dataset_stats);
        toast(`✅ 笔记本保存路径已切换：${res.save_dir}`);
      } else {
        toast(res.error || "切换路径失败", true);
      }
      return;
    } catch (e) {
      toast(`本机存储服务连接失败: ${e}`, true);
      return;
    }
  }
  const res = await postJson("/api/save_dir", {save_dir: dir});
  if (res.ok) {
    document.getElementById("inpSaveDir").value = res.save_dir;
    renderDatasetStats(res.dataset_stats);
    toast(`Orin 保存路径已切换：${res.save_dir}`);
  } else {
    toast(res.error || "切换路径失败", true);
  }
}

async function applyRange() {
  const rng = document.getElementById("selRange").value;
  toast(`正在切换双机测温量程为 ${rng}...`);
  const res = await postJson("/api/range", {range: rng});
  toast(res.ok ? `双机量程已切至 ${rng}` : "切换失败", !res.ok);
}

function flashCameras() {
  for (const id of ["card_cam1", "card_cam2"]) {
    const el = document.getElementById(id);
    el.classList.add("flash");
    setTimeout(() => el.classList.remove("flash"), 260);
  }
}

async function triggerCapture() {
  if (captureBusy) return;
  const dist = parseFloat(document.getElementById("inpDist").value);
  if (!Number.isFinite(dist) || dist <= 0) {
    toast("请输入有效的火源标尺距离 (m)！", true);
    return;
  }
  captureBusy = true;
  const btn = document.getElementById("btnCaptureNow");
  btn.disabled = true;
  btn.textContent = "⏳ 同步采图中...";
  try {
    const res = await postJson("/api/capture", {
      distance_m: dist,
      has_fire: document.getElementById("chkHasFire").checked,
      scene_tag: document.getElementById("inpTag").value.trim(),
    });
    if (res.ok) {
      flashCameras();
      if (winSaverOnline && res.download_zip_path) {
        try {
          const orinZipUrl = `${window.location.origin}${res.download_zip_path}`;
          const targetDir = document.getElementById("inpSaveDir").value.trim() || winSaverDir;
          const wres = await postJson(`${WIN_SAVER_URL}/save`, {
            orin_zip_url: orinZipUrl,
            save_dir: targetDir,
            rel_dir: res.rel_dir,
            csv_row: res.csv_row,
          });
          if (wres.ok) {
            winSaverDir = wres.save_dir;
            renderDatasetStats(wres.dataset_stats);
            toast(`✅ 已保存到笔记本 ${wres.local_path} | 距离 ${dist.toFixed(2)}m | 同步差 ${res.sync_skew_ms}ms`);
          } else {
            renderDatasetStats(res.dataset_stats);
            toast(`⚠️ Orin 已存，但落盘笔记本失败: ${wres.error}`, true);
          }
        } catch (we) {
          renderDatasetStats(res.dataset_stats);
          toast(`⚠️ Orin 已存，本机服务(:8096)未响应: ${we}`, true);
        }
      } else {
        renderDatasetStats(res.dataset_stats);
        toast(`✅ 已采 ${res.frame_id} (Orin) | 距离 ${dist.toFixed(2)}m | 同步差 ${res.sync_skew_ms}ms | 左(.212) ${res.cam1_max_c}°C / 右(.211) ${res.cam2_max_c}°C`);
      }
    } else {
      toast(`❌ 采图失败: ${res.error}`, true);
    }
  } catch (e) {
    toast(`❌ 采图异常: ${e}`, true);
  } finally {
    captureBusy = false;
    btn.disabled = false;
    btn.textContent = "📸 立即同步采图";
  }
}

async function undoLast() {
  const resOrin = await postJson("/api/undo_capture", {});
  if (winSaverOnline) {
    try {
      const wres = await postJson(`${WIN_SAVER_URL}/undo`, {});
      if (wres.ok) {
        renderDatasetStats(wres.dataset_stats);
        toast(`已从笔记本与 Orin 撤销删除：${wres.removed}`);
        return;
      }
      toast(wres.error || "无法撤销", true);
      return;
    } catch (_) {}
  }
  if (resOrin.ok) {
    renderDatasetStats(resOrin.dataset_stats);
    toast(`已撤销并删除：${resOrin.removed}`);
  } else {
    toast(resOrin.error || "无法撤销", true);
  }
}

function renderDatasetStats(ds) {
  if (!ds) return;
  document.getElementById("dsTotal").textContent = `${ds.total} 组`;

  const pills = document.getElementById("distPills");
  const entries = Object.entries(ds.by_distance || {});
  pills.innerHTML = entries.length
    ? entries.map(([d, n]) => `<span class="dist-pill">${d}: <b>${n}</b> 组</span>`).join("")
    : `<span style="font-size:12px;color:var(--muted);">各距离档位统计将在采图后自动汇总</span>`;

  const tb = document.getElementById("recentBody");
  const rec = ds.recent || [];
  tb.innerHTML = rec.length
    ? rec.map(r => `<tr>
        <td>${r.frame_id}</td>
        <td style="color:#fbbf24;font-weight:700;">${r.distance_m} m</td>
        <td>${r.has_fire === "1" ? "🔥 是" : "无"}</td>
        <td>${r.scene_tag || "-"}</td>
        <td style="color:#fb7185;">${r.cam1_max_c} °C</td>
        <td style="color:#fb7185;">${r.cam2_max_c} °C</td>
        <td>${r.disparity_u} px</td>
        <td>${r.sync_skew_ms} ms</td>
      </tr>`).join("")
    : `<tr><td colspan="8" style="color:var(--muted);">（暂无采集记录：激活「空格采图」后按 Space 键或点「立即同步采图」）</td></tr>`;
}

const lastHoverTs = { cam1: 0, cam2: 0 };
async function onHover(ev, camId) {
  const now = performance.now();
  if (now - lastHoverTs[camId] < 80) return;
  lastHoverTs[camId] = now;
  const stage = document.getElementById(`stage_${camId}`);
  const rect = stage.getBoundingClientRect();
  const u = Math.max(0, Math.min(639, Math.round(((ev.clientX - rect.left) / rect.width) * 640)));
  const v = Math.max(0, Math.min(511, Math.round(((ev.clientY - rect.top) / rect.height) * 512)));
  try {
    const r = await fetch(`/api/temp_at?cam=${camId}&u=${u}&v=${v}`);
    const d = await r.json();
    if (!d.ok) return;
    const tip = document.getElementById(`tip_${camId}`);
    tip.textContent = `(${d.u}, ${d.v})  ${d.temp_c.toFixed(2)} °C  (3×3 max: ${d.patch_max_c.toFixed(2)} °C)`;
    tip.style.left = Math.min(ev.clientX - rect.left + 14, rect.width - 230) + "px";
    tip.style.top = Math.max(ev.clientY - rect.top - 28, 6) + "px";
    tip.style.display = "block";
  } catch (_) {}
}
function hideTip(camId) {
  const tip = document.getElementById(`tip_${camId}`);
  if (tip) tip.style.display = "none";
}

async function checkWinSaver() {
  try {
    const r = await fetch(`${WIN_SAVER_URL}/health`, {cache: "no-store"});
    const w = await r.json();
    if (w && w.ok) {
      winSaverOnline = true;
      winSaverDir = w.save_dir || winSaverDir;
      const bd = document.getElementById("bdWinSaver");
      bd.textContent = `💻 笔记本落盘: 在线 (${winSaverDir})`;
      bd.className = "badge ok";
      document.getElementById("lblSaveTarget").textContent = "保存路径 (笔记本)：";
      if (!initialized) {
        document.getElementById("inpSaveDir").value = winSaverDir;
      }
      renderDatasetStats(w.dataset_stats);
      return true;
    }
  } catch (_) {}
  winSaverOnline = false;
  const bd = document.getElementById("bdWinSaver");
  bd.textContent = "💻 笔记本落盘(:8096): 未启动 (暂存 Orin)";
  bd.className = "badge warn";
  document.getElementById("lblSaveTarget").textContent = "保存路径 (Orin 备用)：";
  return false;
}

async function pollStatus() {
  try {
    const winOk = await checkWinSaver();
    const r = await fetch("/api/status");
    const d = await r.json();
    if (!d.ok) return;

    if (!initialized && d.settings) {
      initialized = true;
      document.getElementById("selViewMode").value = d.settings.view_mode;
      document.getElementById("selCmap").value = d.settings.colormap;
      document.getElementById("rngThresh").value = d.settings.fire_thresh_c;
      onThreshSlide(d.settings.fire_thresh_c);
      if (!winOk) {
        document.getElementById("inpSaveDir").value = d.settings.save_dir;
      }
      document.getElementById("chkGroupDist").checked = !!d.settings.group_by_distance;
    }

    let anyFire = false;
    for (const cid of ["cam1", "cam2"]) {
      const c = d.cameras[cid];
      if (!c) continue;
      if ((c.hotspots || []).length > 0) anyFire = true;
      document.getElementById(`${cid}Range`).textContent = `量程: ${c.temp_range}`;
      document.getElementById(`${cid}Meta`).textContent =
        `RTSP ${c.rtsp_fps} fps (${c.rtsp_backend}) | TEMP ${c.temp_fps} Hz (${c.temp_latency_ms}ms)`;
      document.getElementById(`${cid}Max`).textContent = c.max_c != null ? `${c.max_c.toFixed(1)} °C` : "--";
      document.getElementById(`${cid}Min`).textContent = c.min_c != null ? `${c.min_c.toFixed(1)} °C` : "--";
      document.getElementById(`${cid}Avg`).textContent = c.center_c != null ? `${c.center_c.toFixed(1)} / ${c.mean_c.toFixed(1)} °C` : "--";
      document.getElementById(`${cid}Uv`).textContent = c.max_uv ? `(${c.max_uv[0]}, ${c.max_uv[1]})` : "--";
    }

    const bdFire = document.getElementById("bdFire");
    if (anyFire) {
      bdFire.textContent = `🔥 画面存在高温目标 (>=${d.settings.fire_thresh_c}°C)`;
      bdFire.className = "badge alert";
    } else {
      bdFire.textContent = `✅ 画面无高温目标 (<${d.settings.fire_thresh_c}°C)`;
      bdFire.className = "badge ok";
    }

    const g = d.gos || {};
    const bdGos = document.getElementById("bdGos");
    if (g.reachable) {
      bdGos.textContent = `GOS 有线链路 (${g.gos_ip}): 在线 ${g.rtt_ms}ms`;
      bdGos.className = "badge ok";
    } else {
      bdGos.textContent = `GOS 有线链路 (${g.gos_ip}): 未连接`;
      bdGos.className = "badge warn";
    }

    if (!winOk) renderDatasetStats(d.dataset_stats);
    if (d.calib) renderCalibStatus(d.calib);
    if (d.deploy) renderDeployStatus(d.deploy);
    if (d.fire_ctrl) renderFireCtrlStatus(d.fire_ctrl);
    if (d.gos) renderGosFireHandoff(d.gos);
  } catch (_) {}
}

pollStatus();
setInterval(pollStatus, 500);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj, code=HTTPStatus.OK):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self):
        n = int(self.headers.get("Content-Length", "0") or "0")
        return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path in ("/fire", "/fire/"):
            ui_file = Path(__file__).resolve().parent / "fire_ui.html"
            if not ui_file.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "fire_ui.html missing")
                return
            raw = ui_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/fire/status":
            self._send_json({"ok": True, "fire_ctrl": APP.fire_ctrl.status(), "gos": APP.gos.status()})
            return

        if path == "/api/fire/target":
            gos_st = APP.gos.status()
            self._send_json({"ok": True, "target": gos_st.get("last_payload"), "gos": gos_st})
            return

        if path == "/stream_fire_aim":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            try:
                while True:
                    frame = APP.fire_ctrl.render_aim_frame()
                    small = cv2.resize(frame, (APP.preview_width * 2, APP.preview_height), interpolation=cv2.INTER_AREA)
                    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, APP.preview_jpeg_quality])
                    if ok:
                        jpg = enc.tobytes()
                        chunk = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    time.sleep(0.12)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        if path == "/api/status":
            self._send_json({
                "ok": True,
                "settings": APP.get_settings(),
                "cameras": {cid: cam.summary() for cid, cam in APP.cams.items()},
                "gos": APP.gos.status(),
                "dataset_stats": APP.dataset_stats(),
                "calib": APP.calib_status(),
                "deploy": APP.deploy_status(),
                "fire_ctrl": APP.fire_ctrl.status(),
            })
            return

        if path == "/api/calib/epipolar.png":
            p = APP.calib_out_dir / "rectified_epipolar_check.png"
            if not p.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            raw = p.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/calib/download_pair_zip":
            pid = (qs.get("pair_id") or [""])[0].strip()
            target = (APP.calib_data_dir / pid).resolve()
            if not pid or not str(target).startswith(str(APP.calib_data_dir.resolve())) or not target.is_dir():
                self._send_json({"ok": False, "error": "pair not found"}, HTTPStatus.NOT_FOUND)
                return
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
                for f in sorted(target.iterdir()):
                    if f.is_file():
                        zf.write(f, arcname=f.name)
            raw = buf.getvalue()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/calib/download_result_zip":
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
                for fname in ("stereo_calib.json", "stereo_calib.yaml", "rectified_epipolar_check.png"):
                    fp = APP.calib_out_dir / fname
                    if fp.is_file():
                        zf.write(fp, arcname=fname)
            raw = buf.getvalue()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)
            return

        if path.startswith("/stream_deploy/"):
            cid = path.split("/")[-1]
            if cid not in APP.cams:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            try:
                while True:
                    frame = APP.render_deploy_frame(cid)
                    small = cv2.resize(frame, (APP.preview_width, APP.preview_height), interpolation=cv2.INTER_AREA)
                    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, APP.preview_jpeg_quality])
                    if ok:
                        jpg = enc.tobytes()
                        chunk = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    time.sleep(0.12)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        if path.startswith("/stream_calib/"):
            cid = path.split("/")[-1]
            if cid not in APP.cams:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            try:
                while True:
                    frame = APP.render_calib_frame(cid)
                    small = cv2.resize(frame, (APP.preview_width, APP.preview_height), interpolation=cv2.INTER_AREA)
                    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, APP.preview_jpeg_quality])
                    if ok:
                        jpg = enc.tobytes()
                        chunk = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    time.sleep(0.14)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        if path == "/api/temp_at":
            cid = (qs.get("cam") or ["cam1"])[0]
            u = int((qs.get("u") or ["320"])[0])
            v = int((qs.get("v") or ["256"])[0])
            cam = APP.cams.get(cid)
            if not cam:
                self._send_json({"ok": False, "error": "unknown cam"}, HTTPStatus.NOT_FOUND)
                return
            res = cam.query_temp_at(u, v)
            self._send_json({"ok": True, **res} if res else {"ok": False, "error": "no temp matrix yet"})
            return

        if path == "/api/download_zip":
            rel_dir = (qs.get("rel_dir") or [""])[0].strip()
            with APP.lock:
                root = APP.save_dir.resolve()
            target = (root / rel_dir).resolve()
            if not rel_dir or not str(target).startswith(str(root)) or not target.is_dir():
                self._send_json({"ok": False, "error": "sample not found"}, HTTPStatus.NOT_FOUND)
                return
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
                for f in sorted(target.iterdir()):
                    if f.is_file():
                        zf.write(f, arcname=f.name)
            raw = buf.getvalue()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return

        if path.startswith("/api/snapshot/") and path.endswith(".jpg"):
            cid = path.split("/")[-1][:-4]
            cam = APP.cams.get(cid)
            if not cam:
                self._send_json({"ok": False, "error": "unknown cam"}, HTTPStatus.NOT_FOUND)
                return
            st = APP.get_settings()
            frame = cam.render_frame(st["view_mode"], st["colormap"], st["draw_overlay"])
            ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
            raw = enc.tobytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return

        if path.startswith("/stream/"):
            cid = path.split("/")[-1]
            cam = APP.cams.get(cid)
            if not cam:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            try:
                while True:
                    st = APP.get_settings()
                    frame = cam.render_frame(st["view_mode"], st["colormap"], st["draw_overlay"])
                    small = cv2.resize(frame, (APP.preview_width, APP.preview_height), interpolation=cv2.INTER_AREA)
                    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, APP.preview_jpeg_quality])
                    if ok:
                        jpg = enc.tobytes()
                        chunk = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    time.sleep(0.09)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        self._send_json({"ok": False, "error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/settings":
            APP.update_settings(body)
            self._send_json({"ok": True, "settings": APP.get_settings()})
            return

        if path == "/api/save_dir":
            self._send_json(APP.set_save_dir(str(body.get("save_dir") or "")))
            return

        if path == "/api/range":
            rng = str(body.get("range") or "automatic")
            results = {}
            all_ok = True
            for cid, cam in APP.cams.items():
                ok, msg = cam.set_temperature_range(rng)
                results[cid] = {"ok": ok, "msg": msg}
                if not ok:
                    all_ok = False
            self._send_json({"ok": all_ok, "range": rng, "results": results})
            return

        if path == "/api/capture":
            dist = float(body.get("distance_m", 2.0))
            has_fire = bool(body.get("has_fire", True))
            scene_tag = str(body.get("scene_tag") or "")
            self._send_json(APP.capture_stereo_sample(dist, has_fire=has_fire, scene_tag=scene_tag))
            return

        if path == "/api/undo_capture":
            self._send_json(APP.undo_last_capture())
            return

        if path == "/api/calib/config":
            self._send_json(APP.update_calib_config(body))
            return

        if path == "/api/calib/capture":
            self._send_json(APP.capture_calib_pair())
            return

        if path == "/api/calib/delete":
            self._send_json(APP.delete_calib_pair(str(body.get("pair_id") or "")))
            return

        if path == "/api/calib/run":
            self._send_json(APP.execute_stereo_calibration())
            return

        if path == "/api/deploy/config":
            self._send_json(APP.update_deploy_config(body))
            return

        if path == "/api/deploy/measure_sync":
            self._send_json(APP.deploy_measure_sync())
            return

        if path == "/api/fire/locate":
            self._send_json(APP.fire_ctrl.start_extinguish(auto_fire=False))
            return

        if path == "/api/fire/start":
            auto_fire = bool(body.get("auto_fire", False))
            self._send_json(APP.fire_ctrl.start_extinguish(auto_fire=auto_fire))
            return

        if path == "/api/fire/abort":
            self._send_json(APP.fire_ctrl.abort(str(body.get("reason") or "用户手动中止")))
            return

        if path == "/api/fire/config":
            self._send_json(APP.fire_ctrl.update_config(body))
            return

        if path == "/api/fire/solenoid/config":
            self._send_json({"ok": True, "solenoid": APP.solenoid.update_config(body)})
            return

        if path in ("/api/fire/solenoid/trigger", "/api/fire/solenoid/test"):
            self._send_json(APP.fire_ctrl.trigger_solenoid_only())
            return

        if path == "/api/fire/gos_send_target":
            self._send_json(APP.send_fire_target_to_gos(body))
            return

        if path == "/api/fire/gos_extinguish_done":
            self._send_json(APP.gos.send_extinguish_done(body.get("fire_id")))
            return

        if path == "/api/fire/gos_clear_alert":
            self._send_json(APP.gos.clear_fire_alert())
            return

        if path == "/api/fire/gos_arrived":
            self._send_json(APP.gos.record_gos_arrived(body))
            return

        self._send_json({"ok": False, "error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)


def main():
    global APP
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(Path(__file__).resolve().parent / "cameras_config.json"))
    p.add_argument("--save-dir", default=str(Path.home() / "orin_detect_fire" / "datasets" / "run_01"))
    p.add_argument("--port", type=int, default=8095)
    args = p.parse_args()

    APP = AppState(Path(args.config), Path(args.save_dir))
    APP.start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"[ThermalWeb] Listening on http://0.0.0.0:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        APP.stop()


if __name__ == "__main__":
    main()
