#!/usr/bin/env python3
"""Training-Free Real-Time Stereo Thermal 3D Ranging Engine.

Uses calibrated stereo parameters (stereo_calib.json) + raw 640x512 float32
temperature matrices from Left (10.21.31.212) and Right (10.21.31.211)
cameras to compute real-time 3D coordinates (X, Y, Z) in meters.

Coordinate convention (rig-midpoint centered rectified frame):
  +X : Right (meters; 0.0 = straight ahead between left & right lenses)
  +Y : Down  (meters; negative = above camera optical axis)
  +Z : Forward depth (meters)
"""
import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


class StereoThermalRanger:
    def __init__(self, calib: Optional[dict] = None):
        self.ready = False
        self.calib_meta: Dict = {}
        self.image_size: Tuple[int, int] = (640, 512)
        self.baseline_m: float = 0.0
        self.f_rect: float = 0.0
        self.K1 = self.D1 = self.K2 = self.D2 = None
        self.R1 = self.R2 = self.P1 = self.P2 = self.Q = None
        self.map1x = self.map1y = self.map2x = self.map2y = None

        # Temporal EMA smoother state for primary target
        self._ema_xyz: Optional[np.ndarray] = None
        self._ema_ts: float = 0.0

        if calib:
            self.load_calib(calib)

    def load_calib(self, calib: dict) -> bool:
        if not isinstance(calib, dict) or not calib.get("ok"):
            self.ready = False
            return False
        try:
            w, h = int(calib["image_size"][0]), int(calib["image_size"][1])
            self.image_size = (w, h)
            self.K1 = np.asarray(calib["K_left"], dtype=np.float64)
            self.D1 = np.asarray(calib["D_left"], dtype=np.float64)
            self.K2 = np.asarray(calib["K_right"], dtype=np.float64)
            self.D2 = np.asarray(calib["D_right"], dtype=np.float64)
            self.R1 = np.asarray(calib["R1"], dtype=np.float64)
            self.R2 = np.asarray(calib["R2"], dtype=np.float64)
            self.P1 = np.asarray(calib["P1"], dtype=np.float64)
            self.P2 = np.asarray(calib["P2"], dtype=np.float64)
            self.Q = np.asarray(calib["Q"], dtype=np.float64)
            self.baseline_m = float(calib.get("baseline_m") or (float(calib["baseline_mm"]) / 1000.0))
            self.f_rect = float(self.P1[0, 0])
            self.map1x, self.map1y = cv2.initUndistortRectifyMap(
                self.K1, self.D1, self.R1, self.P1, self.image_size, cv2.CV_32FC1
            )
            self.map2x, self.map2y = cv2.initUndistortRectifyMap(
                self.K2, self.D2, self.R2, self.P2, self.image_size, cv2.CV_32FC1
            )
            self.calib_meta = {
                "calibrated_at": calib.get("calibrated_at", ""),
                "baseline_mm": round(self.baseline_m * 1000.0, 2),
                "rms_stereo_px": calib.get("rms_stereo_px"),
                "epipolar_mean_dy_px": calib.get("epipolar_mean_dy_px"),
                "f_rect_px": round(self.f_rect, 2),
            }
            self._ema_xyz = None
            self.ready = True
            return True
        except Exception:
            self.ready = False
            return False

    def reset_smoother(self):
        self._ema_xyz = None
        self._ema_ts = 0.0

    def _rectify_pt(self, u: float, v: float, side: str) -> Tuple[float, float]:
        pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
        if side == "left":
            r = cv2.undistortPoints(pt, self.K1, self.D1, R=self.R1, P=self.P1)[0, 0]
        else:
            r = cv2.undistortPoints(pt, self.K2, self.D2, R=self.R2, P=self.P2)[0, 0]
        return float(r[0]), float(r[1])

    def _unrectify_pt(self, u_r: float, v_r: float, side: str) -> Tuple[float, float]:
        """Map a rectified pixel (u_r, v_r) back to raw distorted camera pixel for overlay."""
        P = self.P1 if side == "left" else self.P2
        R = self.R1 if side == "left" else self.R2
        K = self.K1 if side == "left" else self.K2
        D = self.D1 if side == "left" else self.D2
        fx, fy = float(P[0, 0]), float(P[1, 1])
        cx, cy = float(P[0, 2]), float(P[1, 2])
        ray_rect = np.array([(u_r - cx) / fx, (v_r - cy) / fy, 1.0], dtype=np.float64)
        ray_cam = R.T @ ray_rect
        proj, _ = cv2.projectPoints(
            ray_cam.reshape(1, 1, 3),
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            K,
            D,
        )
        p = proj[0, 0]
        return float(p[0]), float(p[1])

    def _triangulate_rect(
        self,
        u1_r: float,
        v1_r: float,
        u2_r: float,
        v2_r: float,
        min_disp_px: float = 1.5,
        max_disp_px: float = 340.0,
    ) -> Optional[dict]:
        disp = float(u1_r - u2_r)
        dy = float(abs(v1_r - v2_r))
        if disp < min_disp_px or disp > max_disp_px:
            return None
        vec = self.Q @ np.array([u1_r, v1_r, disp, 1.0], dtype=np.float64)
        if abs(vec[3]) < 1e-9:
            return None
        xyz_left_m = (vec[:3] / vec[3]) / 1000.0
        z_m = float(xyz_left_m[2])
        if z_m <= 0.15 or z_m > 80.0:
            return None
        # Shift X from left camera optical center to stereo rig midpoint (X=0 is straight ahead)
        x_mid = float(xyz_left_m[0]) - self.baseline_m * 0.5
        y_mid = float(xyz_left_m[1])
        range_m = math.sqrt(x_mid * x_mid + y_mid * y_mid + z_m * z_m)
        az_deg = math.degrees(math.atan2(x_mid, z_m))
        el_deg = math.degrees(math.atan2(-y_mid, z_m))
        # Theoretical depth sigma for +/-0.5px disparity uncertainty
        est_sigma_m = (z_m * z_m) / max(1.0, self.f_rect * self.baseline_m) * 0.5
        return {
            "xyz_m": [round(x_mid, 3), round(y_mid, 3), round(z_m, 3)],
            "xyz_left_m": [round(float(xyz_left_m[0]), 3), round(y_mid, 3), round(z_m, 3)],
            "depth_m": round(z_m, 3),
            "range_m": round(range_m, 3),
            "azimuth_deg": round(az_deg, 2),
            "elevation_deg": round(el_deg, 2),
            "disparity_rect_px": round(disp, 2),
            "epipolar_dy_px": round(dy, 2),
            "est_sigma_m": round(est_sigma_m, 3),
        }

    @staticmethod
    def _extract_hot_blobs(tm: np.ndarray, thresh_c: float, min_area_px: int, max_blobs: int = 8) -> List[dict]:
        mask = (tm >= float(thresh_c)).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs = []
        for idx in range(1, n_lbl):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < int(min_area_px):
                continue
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            w = int(stats[idx, cv2.CC_STAT_WIDTH])
            h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            sub_mask = (labels[y : y + h, x : x + w] == idx)
            sub_temp = tm[y : y + h, x : x + w]
            vals = sub_temp[sub_mask]
            max_c = float(vals.max())
            mean_c = float(vals.mean())

            # Sub-pixel temperature-weighted centroid (strongly weighted toward hottest core)
            ys_l, xs_l = np.nonzero(sub_mask)
            weights = np.power(np.maximum(0.0, vals - float(thresh_c)), 1.5) + 0.1
            wsum = float(weights.sum())
            cu = float(x) + float(np.sum(xs_l * weights) / wsum)
            cv_y = float(y) + float(np.sum(ys_l * weights) / wsum)

            peak_idx = int(np.argmax(vals))
            pu = int(x + xs_l[peak_idx])
            pv = int(y + ys_l[peak_idx])
            blobs.append({
                "bbox": [x, y, w, h],
                "area_px": area,
                "max_c": round(max_c, 2),
                "mean_c": round(mean_c, 2),
                "centroid_uv": [round(cu, 2), round(cv_y, 2)],
                "peak_uv": [pu, pv],
            })
        blobs.sort(key=lambda b: b["max_c"], reverse=True)
        return blobs[:max_blobs]

    @staticmethod
    def _subpixel_peak(tm: np.ndarray) -> Tuple[float, float, float]:
        h, w = tm.shape
        idx = int(np.argmax(tm))
        py, px = divmod(idx, w)
        max_c = float(tm[py, px])
        x0, x1 = max(0, px - 2), min(w, px + 3)
        y0, y1 = max(0, py - 2), min(h, py + 3)
        patch = tm[y0:y1, x0:x1]
        med = float(np.median(tm))
        floor_c = max_c - max(3.0, 0.15 * max(0.0, max_c - med))
        mask = patch >= floor_c
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return float(px), float(py), max_c
        vals = patch[mask]
        weights = np.maximum(0.1, vals - floor_c + 0.2)
        cu = float(x0) + float(np.sum(xs * weights) / np.sum(weights))
        cv_y = float(y0) + float(np.sum(ys * weights) / np.sum(weights))
        return cu, cv_y, max_c

    def estimate(
        self,
        tm_left: Optional[np.ndarray],
        tm_right: Optional[np.ndarray],
        thresh_c: float = 50.0,
        min_area_px: int = 6,
        mode: str = "hotspot_centroid",
        max_epi_dy_px: float = 10.0,
        min_disp_px: float = 1.5,
        smooth_alpha: float = 0.0,
    ) -> dict:
        """Run training-free stereo thermal 3D ranging on a pair of 640x512 float32 temp maps."""
        t0 = time.monotonic()
        if not self.ready:
            return {"ok": False, "reason": "未加载双目标定文件 (请先在 ② 标定模式完成标定)", "targets": []}
        if tm_left is None or tm_right is None:
            return {"ok": False, "reason": "等待左右温度矩阵就绪...", "targets": []}

        tm1 = tm_left.astype(np.float32)
        tm2 = tm_right.astype(np.float32)
        targets: List[dict] = []
        reason = ""
        diag = {
            "left_max_c": round(float(tm1.max()), 2),
            "right_max_c": round(float(tm2.max()), 2),
            "left_blobs": 0,
            "right_blobs": 0,
            "mode": mode,
        }

        if mode == "max_peak":
            u1, v1, c1 = self._subpixel_peak(tm1)
            u2, v2, c2 = self._subpixel_peak(tm2)
            if c1 < thresh_c or c2 < thresh_c:
                reason = f"双目最高温未同时达到阈值 {thresh_c:.0f}°C（左 {c1:.1f}°C / 右 {c2:.1f}°C）"
            else:
                u1_r, v1_r = self._rectify_pt(u1, v1, "left")
                u2_r, v2_r = self._rectify_pt(u2, v2, "right")
                dy = abs(v1_r - v2_r)
                disp = u1_r - u2_r
                if dy > max_epi_dy_px:
                    reason = f"左右最高温点不在同一极线（|Δy|={dy:.1f}px > {max_epi_dy_px:.0f}px，可能指向不同热源）"
                else:
                    tri = self._triangulate_rect(u1_r, v1_r, u2_r, v2_r, min_disp_px=min_disp_px)
                    if tri is None:
                        reason = f"校正视差异常（d={disp:.1f}px，目标可能过远或不在共同视野）"
                    else:
                        targets.append({
                            "id": 1,
                            "temp_c": round(max(c1, c2), 2),
                            "temp_left_c": round(c1, 2),
                            "temp_right_c": round(c2, 2),
                            "left_uv": [round(u1, 1), round(v1, 1)],
                            "right_uv": [round(u2, 1), round(v2, 1)],
                            "left_bbox": [int(round(u1)) - 12, int(round(v1)) - 12, 24, 24],
                            "right_bbox": [int(round(u2)) - 12, int(round(v2)) - 12, 24, 24],
                            "area_px": 1,
                            "match_score": 1.0,
                            **tri,
                        })

        elif mode == "ncc_rectified":
            blobs_l = self._extract_hot_blobs(tm1, thresh_c, min_area_px, max_blobs=4)
            diag["left_blobs"] = len(blobs_l)
            if not blobs_l:
                reason = f"左目未检测到 >= {thresh_c:.0f}°C（面积 >= {min_area_px}px）的热源"
            else:
                r1 = cv2.remap(tm1, self.map1x, self.map1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                r2 = cv2.remap(tm2, self.map2x, self.map2y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                H, W = r1.shape
                for b in blobs_l[:3]:
                    u1, v1 = b["centroid_uv"]
                    u1_r, v1_r = self._rectify_pt(u1, v1, "left")
                    bw, bh = b["bbox"][2], b["bbox"][3]
                    half = min(38, max(16, int(max(bw, bh) * 0.65)))
                    cx_i, cy_i = int(round(u1_r)), int(round(v1_r))
                    if cx_i - half < 2 or cx_i + half >= W - 2 or cy_i - half < 2 or cy_i + half >= H - 2:
                        continue
                    tpl = r1[cy_i - half : cy_i + half + 1, cx_i - half : cx_i + half + 1]
                    if float(tpl.std()) < 0.35:
                        continue
                    v_pad = min(8, max(3, int(round(max_epi_dy_px))))
                    sy0 = max(0, cy_i - half - v_pad)
                    sy1 = min(H, cy_i + half + 1 + v_pad)
                    # Search u2_r <= cx_i - min_disp_px (positive disparity)
                    sx0 = 0
                    sx1 = min(W, cx_i + half + 1 - int(math.floor(min_disp_px)))
                    if sx1 - sx0 < tpl.shape[1] + 2 or sy1 - sy0 < tpl.shape[0]:
                        continue
                    strip = r2[sy0:sy1, sx0:sx1]
                    res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if max_val < 0.55:
                        continue
                    mx, my = max_loc
                    # Parabolic sub-pixel refinement in x
                    dx_sub = 0.0
                    if 0 < mx < res.shape[1] - 1:
                        l_v, c_v, r_v = float(res[my, mx - 1]), float(res[my, mx]), float(res[my, mx + 1])
                        denom = (l_v - 2.0 * c_v + r_v)
                        if abs(denom) > 1e-6:
                            dx_sub = float(np.clip(0.5 * (l_v - r_v) / denom, -0.5, 0.5))
                    dy_sub = 0.0
                    if 0 < my < res.shape[0] - 1:
                        t_v, c_v, b_v = float(res[my - 1, mx]), float(res[my, mx]), float(res[my + 1, mx])
                        denom = (t_v - 2.0 * c_v + b_v)
                        if abs(denom) > 1e-6:
                            dy_sub = float(np.clip(0.5 * (t_v - b_v) / denom, -0.5, 0.5))

                    u2_r = float(sx0 + mx + half) + dx_sub
                    v2_r = float(sy0 + my + half) + dy_sub
                    # Keep exact sub-pixel offset from (cx_i, cy_i) vs (u1_r, v1_r)
                    u2_r += (u1_r - float(cx_i))
                    v2_r += (v1_r - float(cy_i))
                    tri = self._triangulate_rect(u1_r, v1_r, u2_r, v2_r, min_disp_px=min_disp_px)
                    if tri is None:
                        continue
                    u2_raw, v2_raw = self._unrectify_pt(u2_r, v2_r, "right")
                    ix2 = int(np.clip(round(u2_raw), 0, W - 1))
                    iy2 = int(np.clip(round(v2_raw), 0, H - 1))
                    p2_patch = tm2[max(0, iy2 - 4) : min(H, iy2 + 5), max(0, ix2 - 4) : min(W, ix2 + 5)]
                    c2_est = float(p2_patch.max()) if p2_patch.size else float(tm2[iy2, ix2])
                    targets.append({
                        "id": len(targets) + 1,
                        "temp_c": round(max(b["max_c"], c2_est), 2),
                        "temp_left_c": b["max_c"],
                        "temp_right_c": round(c2_est, 2),
                        "left_uv": [round(u1, 1), round(v1, 1)],
                        "right_uv": [round(u2_raw, 1), round(v2_raw, 1)],
                        "left_bbox": b["bbox"],
                        "right_bbox": [int(round(u2_raw - bw / 2)), int(round(v2_raw - bh / 2)), bw, bh],
                        "area_px": b["area_px"],
                        "match_score": round(float(max_val), 3),
                        **tri,
                    })
                if not targets:
                    reason = "极线模板互相关未找到可靠匹配（目标可能仅在单目视野内或纹理对比不足）"

        else:
            # Default: "hotspot_centroid" (multi-target connected-component weighted centroid + epipolar match)
            blobs_l = self._extract_hot_blobs(tm1, thresh_c, min_area_px)
            blobs_r = self._extract_hot_blobs(tm2, thresh_c, min_area_px)
            diag["left_blobs"] = len(blobs_l)
            diag["right_blobs"] = len(blobs_r)
            if not blobs_l or not blobs_r:
                reason = f"未在双目同时检测到 >= {thresh_c:.0f}°C（面积 >= {min_area_px}px）的热源（左 {len(blobs_l)} / 右 {len(blobs_r)}）"
            else:
                rect_l = [self._rectify_pt(b["centroid_uv"][0], b["centroid_uv"][1], "left") for b in blobs_l]
                rect_r = [self._rectify_pt(b["centroid_uv"][0], b["centroid_uv"][1], "right") for b in blobs_r]
                cands = []
                for i, bl in enumerate(blobs_l):
                    u1_r, v1_r = rect_l[i]
                    for j, br in enumerate(blobs_r):
                        u2_r, v2_r = rect_r[j]
                        dy = abs(v1_r - v2_r)
                        if dy > max_epi_dy_px:
                            continue
                        disp = u1_r - u2_r
                        if disp < min_disp_px or disp > 340.0:
                            continue
                        t_diff = abs(bl["max_c"] - br["max_c"])
                        if t_diff > max(20.0, 0.35 * max(bl["max_c"], br["max_c"])):
                            continue
                        a_ratio = max(bl["area_px"], br["area_px"]) / max(1, min(bl["area_px"], br["area_px"]))
                        if a_ratio > 5.0:
                            continue
                        # Lower cost is better
                        cost = dy * 2.0 + (a_ratio - 1.0) * 1.5 + t_diff * 0.05
                        cands.append((cost, i, j))
                cands.sort(key=lambda x: x[0])
                used_l, used_r = set(), set()
                for cost, i, j in cands:
                    if i in used_l or j in used_r:
                        continue
                    u1_r, v1_r = rect_l[i]
                    u2_r, v2_r = rect_r[j]
                    tri = self._triangulate_rect(u1_r, v1_r, u2_r, v2_r, min_disp_px=min_disp_px)
                    if tri is None:
                        continue
                    used_l.add(i)
                    used_r.add(j)
                    bl, br = blobs_l[i], blobs_r[j]
                    score = max(0.0, min(1.0, 1.0 - cost / (max_epi_dy_px * 2.5 + 5.0)))
                    targets.append({
                        "id": len(targets) + 1,
                        "temp_c": round(max(bl["max_c"], br["max_c"]), 2),
                        "temp_left_c": bl["max_c"],
                        "temp_right_c": br["max_c"],
                        "left_uv": bl["centroid_uv"],
                        "right_uv": br["centroid_uv"],
                        "left_bbox": bl["bbox"],
                        "right_bbox": br["bbox"],
                        "area_px": int(round(0.5 * (bl["area_px"] + br["area_px"]))),
                        "match_score": round(score, 3),
                        **tri,
                    })
                targets.sort(key=lambda t: t["temp_c"], reverse=True)
                for k, t in enumerate(targets, 1):
                    t["id"] = k
                if not targets:
                    reason = f"检测到热源（左 {len(blobs_l)} / 右 {len(blobs_r)}），但未满足极线共线(|Δy|<={max_epi_dy_px:.0f}px)与正视差约束"

        # Optional EMA temporal smoothing on primary target (targets[0])
        now = time.time()
        if targets and smooth_alpha > 0.0:
            raw_xyz = np.array(targets[0]["xyz_m"], dtype=np.float64)
            if (
                self._ema_xyz is not None
                and (now - self._ema_ts) < 2.0
                and float(np.linalg.norm(raw_xyz - self._ema_xyz)) < 0.85
            ):
                a = float(np.clip(smooth_alpha, 0.05, 1.0))
                self._ema_xyz = a * raw_xyz + (1.0 - a) * self._ema_xyz
            else:
                self._ema_xyz = raw_xyz.copy()
            self._ema_ts = now
            sx, sy, sz = float(self._ema_xyz[0]), float(self._ema_xyz[1]), float(self._ema_xyz[2])
            targets[0]["xyz_raw_m"] = list(targets[0]["xyz_m"])
            targets[0]["xyz_m"] = [round(sx, 3), round(sy, 3), round(sz, 3)]
            targets[0]["depth_m"] = round(sz, 3)
            targets[0]["range_m"] = round(math.sqrt(sx * sx + sy * sy + sz * sz), 3)
            targets[0]["azimuth_deg"] = round(math.degrees(math.atan2(sx, sz)), 2)
            targets[0]["elevation_deg"] = round(math.degrees(math.atan2(-sy, sz)), 2)
        elif not targets and (now - self._ema_ts) > 2.0:
            self._ema_xyz = None

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "ready": True,
            "timestamp": round(now, 3),
            "elapsed_ms": elapsed_ms,
            "reason": reason,
            "calib": self.calib_meta,
            "diag": diag,
            "targets": targets,
            "primary": targets[0] if targets else None,
        }
