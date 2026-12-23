#!/usr/bin/env python3
"""Thermal (LWIR) Stereo Chessboard Calibration Engine for HM-TD2068T-10/Q (640x512).

Features tailored for infrared/thermal chessboards:
- Operates directly on raw 640x512 float32 temperature matrices (no H.264 artifacts, no OSD text)
  with fallback to grayscale JPEG/PNG.
- Automatic robust percentile normalization (p1..p99) + optional CLAHE contrast enhancement.
- Automatic thermal polarity handling (detects corners on both normal and inverted thermal maps).
- Uses OpenCV Sector-Based detector (findChessboardCornersSB) with fallback to classic
  findChessboardCorners + sub-pixel refinement (cornerSubPix).
- Full mono + stereo calibration (K1, D1, K2, D2, R, T, E, F, R1, R2, P1, P2, Q),
  automatic outlier frame rejection, epipolar line error check, rectified epipolar preview image,
  and export to both stereo_calib.json and OpenCV-compatible stereo_calib.yaml.

CLI usage:
  python3 stereo_thermal_calib.py --data-dir ~/orin_detect_fire/calib_data/session_01 \
      --cols 9 --rows 6 --square-mm 50.0 --out-dir ~/orin_detect_fire/calib
"""
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def temp_to_gray_u8(temp_map: np.ndarray, use_clahe: bool = False) -> np.ndarray:
    """Convert raw float32 Celsius matrix (H, W) into uint8 grayscale without clipping small heated boards.

    Note: A heated calibration board in a cold room often occupies < 2% of pixels, so p99 clipping
    would saturate the board to solid white (255). Full min..max preserves board contrast cleanly.
    """
    tm = temp_map.astype(np.float32)
    lo = float(np.percentile(tm, 0.5))
    hi = float(tm.max())
    if hi - lo < 1e-4:
        return np.zeros(tm.shape, dtype=np.uint8)
    gray = np.clip((tm - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    return gray


def detect_thermal_chessboard_from_temp(
    temp_map: np.ndarray,
    pattern_size: Tuple[int, int],
    use_clahe: bool = False,
) -> Tuple[bool, Optional[np.ndarray], str]:
    """Smart thermal chessboard detector directly on a 640x512 float32 temperature matrix.

    1) When a localized heated board is present (tmax - p95 >= 8 C), tries the fast Hot-ROI
       2x/3x path FIRST (~40-70ms instead of ~1s full-frame exhaustive search).
    2) Falls back to full-frame min..max detection (and Hot-ROI for lower contrast >= 4 C).
    """
    tm = temp_map.astype(np.float32)
    g_full = temp_to_gray_u8(tm, use_clahe=use_clahe)
    h_img, w_img = tm.shape
    p95 = float(np.percentile(tm, 95.0))
    tmax = float(tm.max())

    def _try_hot_roi() -> Tuple[bool, Optional[np.ndarray], str]:
        for thr in (max(p95 + 6.0, tmax - 45.0), p95 + 2.5):
            mask = (tm >= thr).astype(np.uint8)
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if n_lbl <= 1:
                continue
            comp_ids = sorted(range(1, n_lbl), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)[:2]
            for cid in comp_ids:
                area = int(stats[cid, cv2.CC_STAT_AREA])
                if area < 300:
                    continue
                x = int(stats[cid, cv2.CC_STAT_LEFT])
                y = int(stats[cid, cv2.CC_STAT_TOP])
                w = int(stats[cid, cv2.CC_STAT_WIDTH])
                h = int(stats[cid, cv2.CC_STAT_HEIGHT])
                pad = max(14, int(max(w, h) * 0.22))
                x0, y0 = max(0, x - pad), max(0, y - pad)
                x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
                roi = tm[y0:y1, x0:x1]
                r_lo = float(np.percentile(roi, 3.0))
                r_hi = float(np.percentile(roi, 99.0))
                if r_hi - r_lo < 1.0:
                    continue
                g_roi = np.clip((roi - r_lo) / (r_hi - r_lo) * 255.0, 0, 255).astype(np.uint8)
                for scale in (2.0, 3.0):
                    up = cv2.resize(g_roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    ok_r, c_r, m_r = detect_thermal_chessboard(up, pattern_size, try_invert=True, use_sb=True)
                    if ok_r and c_r is not None:
                        c_orig = c_r.copy()
                        c_orig[:, 0, 0] = c_orig[:, 0, 0] / scale + float(x0)
                        c_orig[:, 0, 1] = c_orig[:, 0, 1] / scale + float(y0)
                        if min(w, h) >= 45:
                            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
                            try:
                                c_orig = cv2.cornerSubPix(g_full, c_orig.astype(np.float32), (3, 3), (-1, -1), criteria)
                            except Exception:
                                pass
                        return True, c_orig.astype(np.float32), f"ROI{int(scale)}x_{m_r}"
        return False, None, "not_found"

    # Fast path: heated board clearly warmer than ambient -> Hot-ROI first
    if tmax - p95 >= 8.0:
        ok, corners, method = _try_hot_roi()
        if ok:
            return True, corners, method

    # Full-frame min..max detection
    ok, corners, method = detect_thermal_chessboard(g_full, pattern_size, try_invert=True, use_sb=True)
    if ok:
        return True, corners, method

    # Lower-contrast Hot-ROI fallback
    if 4.0 <= (tmax - p95) < 8.0:
        ok, corners, method = _try_hot_roi()
        if ok:
            return True, corners, method

    return False, None, "not_found"


def detect_thermal_chessboard(
    gray_u8: np.ndarray,
    pattern_size: Tuple[int, int],
    try_invert: bool = True,
    use_sb: bool = True,
) -> Tuple[bool, Optional[np.ndarray], str]:
    """Detect chessboard inner corners (cols, rows) on a thermal uint8 image.

    Returns: (found, corners_Nx1x2_float32, method_str)
    """
    cols, rows = int(pattern_size[0]), int(pattern_size[1])
    if gray_u8 is None or gray_u8.ndim != 2:
        return False, None, "invalid_image"

    candidates = [("norm", gray_u8)]
    if try_invert:
        candidates.append(("inv", 255 - gray_u8))

    sb_flags = (
        cv2.CALIB_CB_EXHAUSTIVE
        | cv2.CALIB_CB_ACCURACY
        | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    classic_flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)

    # 1. Prefer Sector-Based detector (much more reliable on blurred thermal edges)
    if use_sb and hasattr(cv2, "findChessboardCornersSB"):
        for pol, img in candidates:
            try:
                ok, corners = cv2.findChessboardCornersSB(img, (cols, rows), flags=sb_flags)
                if ok and corners is not None and len(corners) == cols * rows:
                    corners = corners.astype(np.float32)
                    corners = _ensure_consistent_order(corners, cols, rows)
                    return True, corners, f"SB_{pol}"
            except Exception:
                pass

    # 2. Fallback: classic adaptive-threshold detector + sub-pixel refinement
    for pol, img in candidates:
        ok, corners = cv2.findChessboardCorners(img, (cols, rows), flags=classic_flags)
        if ok and corners is not None and len(corners) == cols * rows:
            refined = cv2.cornerSubPix(img, corners, (7, 7), (-1, -1), criteria)
            refined = _ensure_consistent_order(refined.astype(np.float32), cols, rows)
            return True, refined, f"classic_{pol}"

    return False, None, "not_found"


def _ensure_consistent_order(corners: np.ndarray, cols: int, rows: int) -> np.ndarray:
    """Guarantee right-handed canonical ordering (only 180-deg rotation allowed, never mirror flip)."""
    pts = corners.reshape(rows, cols, 2)
    dx = pts[0, -1, 0] - pts[0, 0, 0]
    dy = pts[-1, 0, 1] - pts[0, 0, 1]
    if dx < 0 and dy < 0:
        return corners[::-1].copy()
    if dx < 0 and abs(dx) >= abs(dy):
        return corners[::-1].copy()
    return corners


def _align_stereo_pair_order(c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Ensure c2 is not 180-deg reversed relative to c1 by checking disparity coherence."""
    d_same = c1.reshape(-1, 2) - c2.reshape(-1, 2)
    d_rev = c1.reshape(-1, 2) - c2[::-1].reshape(-1, 2)
    spread_same = float(np.std(d_same[:, 0]) + np.std(d_same[:, 1]))
    spread_rev = float(np.std(d_rev[:, 0]) + np.std(d_rev[:, 1]))
    if spread_rev < spread_same:
        return c2[::-1].copy()
    return c2


def _make_optical_prior(image_size: Tuple[int, int], focal_mm: float = 10.0, pixel_pitch_um: float = 12.0) -> Tuple[np.ndarray, np.ndarray]:
    """Optical prior for HM-TD2068T-10/Q (640x512, 12um pixel pitch, 10mm lens -> fx=fy=833.33px)."""
    w, h = float(image_size[0]), float(image_size[1])
    f_px = (focal_mm * 1000.0 / pixel_pitch_um) * (w / 640.0)
    K = np.array([[f_px, 0.0, w / 2.0], [0.0, f_px, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros((5, 1), dtype=np.float64)
    return K, D


def make_object_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    objp = np.zeros((cols * rows, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * float(square_mm)
    return objp


def load_pair_gray(pair_dir: Path, source: str = "temp", use_clahe: bool = True) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load (left_gray_u8, right_gray_u8) from a captured pair folder."""
    imgs = []
    for cid in ("cam1", "cam2"):
        gray = None
        npy_p = pair_dir / f"{cid}_temp_c.npy"
        jpg_p = pair_dir / f"{cid}_p2p.jpg"
        rtsp_p = pair_dir / f"{cid}_rtsp.png"
        if source == "temp" and npy_p.is_file():
            gray = temp_to_gray_u8(np.load(npy_p), use_clahe=use_clahe)
        elif source == "p2p" and jpg_p.is_file():
            gray = cv2.imread(str(jpg_p), cv2.IMREAD_GRAYSCALE)
        elif source == "rtsp" and rtsp_p.is_file():
            gray = cv2.imread(str(rtsp_p), cv2.IMREAD_GRAYSCALE)
        elif npy_p.is_file():
            gray = temp_to_gray_u8(np.load(npy_p), use_clahe=use_clahe)
        elif jpg_p.is_file():
            gray = cv2.imread(str(jpg_p), cv2.IMREAD_GRAYSCALE)
        imgs.append(gray)
    return imgs[0], imgs[1]


def _per_view_reproj_error(
    objp: np.ndarray,
    img_pts: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
) -> float:
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, D)
    diff = img_pts.reshape(-1, 2) - proj.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def write_opencv_yaml(path: Path, data: dict) -> None:
    """Write human-readable OpenCV / ROS-friendly YAML without requiring PyYAML."""
    def fmt_mat(mat: List[List[float]]) -> str:
        arr = np.asarray(mat, dtype=np.float64)
        flat = ", ".join(f"{v:.8f}" for v in arr.ravel())
        return f"{{rows: {arr.shape[0]}, cols: {arr.shape[1]}, data: [{flat}]}}"

    lines = [
        "# Thermal Stereo Calibration (Left=10.21.31.212, Right=10.21.31.211)",
        f"calibrated_at: \"{data['calibrated_at']}\"",
        f"image_width: {data['image_size'][0]}",
        f"image_height: {data['image_size'][1]}",
        f"board_cols: {data['board']['cols']}",
        f"board_rows: {data['board']['rows']}",
        f"square_size_mm: {data['board']['square_mm']}",
        f"pairs_used: {data['pairs_used']}",
        f"baseline_mm: {data['baseline_mm']:.4f}",
        f"baseline_m: {data['baseline_m']:.6f}",
        f"rms_left_px: {data['rms_left_px']:.4f}",
        f"rms_right_px: {data['rms_right_px']:.4f}",
        f"rms_stereo_px: {data['rms_stereo_px']:.4f}",
        f"epipolar_mean_dy_px: {data['epipolar_mean_dy_px']:.4f}",
        f"K_left: {fmt_mat(data['K_left'])}",
        f"D_left: {fmt_mat(data['D_left'])}",
        f"K_right: {fmt_mat(data['K_right'])}",
        f"D_right: {fmt_mat(data['D_right'])}",
        f"R: {fmt_mat(data['R'])}",
        f"T_mm: {fmt_mat(data['T_mm'])}",
        f"E: {fmt_mat(data['E'])}",
        f"F: {fmt_mat(data['F'])}",
        f"R1: {fmt_mat(data['R1'])}",
        f"R2: {fmt_mat(data['R2'])}",
        f"P1: {fmt_mat(data['P1'])}",
        f"P2: {fmt_mat(data['P2'])}",
        f"Q: {fmt_mat(data['Q'])}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stereo_calibration(
    data_dir: Path,
    cols: int,
    rows: int,
    square_mm: float,
    out_dir: Path,
    source: str = "temp",
    use_clahe: bool = True,
    reject_outliers_px: float = 1.5,
) -> dict:
    """Run full mono + stereo calibration on all valid pair folders under data_dir."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect candidate pair folders (direct subdirs containing cam1_temp_c.npy or cam1_p2p.jpg)
    pair_dirs = sorted(
        d for d in data_dir.rglob("*")
        if d.is_dir() and ((d / "cam1_temp_c.npy").is_file() or (d / "cam1_p2p.jpg").is_file())
    )
    if not pair_dirs:
        return {"ok": False, "error": f"目录中未找到任何标定图像对: {data_dir}"}

    objp = make_object_points(cols, rows, square_mm)
    obj_points: List[np.ndarray] = []
    pts_left: List[np.ndarray] = []
    pts_right: List[np.ndarray] = []
    used_names: List[str] = []
    sample_pair_imgs = None
    best_board_area = -1.0
    image_size = None
    per_pair_status = []

    for pd in pair_dirs:
        npy1, npy2 = pd / "cam1_temp_c.npy", pd / "cam2_temp_c.npy"
        if source == "temp" and npy1.is_file() and npy2.is_file():
            tm1, tm2 = np.load(npy1), np.load(npy2)
            g1 = temp_to_gray_u8(tm1, use_clahe=use_clahe)
            g2 = temp_to_gray_u8(tm2, use_clahe=use_clahe)
            ok1, c1, m1 = detect_thermal_chessboard_from_temp(tm1, (cols, rows), use_clahe=use_clahe)
            ok2, c2, m2 = detect_thermal_chessboard_from_temp(tm2, (cols, rows), use_clahe=use_clahe)
        else:
            g1, g2 = load_pair_gray(pd, source=source, use_clahe=use_clahe)
            if g1 is None or g2 is None:
                per_pair_status.append({"pair": pd.name, "ok": False, "reason": "missing_image"})
                continue
            ok1, c1, m1 = detect_thermal_chessboard(g1, (cols, rows))
            ok2, c2, m2 = detect_thermal_chessboard(g2, (cols, rows))
        if g1.shape != g2.shape:
            per_pair_status.append({"pair": pd.name, "ok": False, "reason": "shape_mismatch"})
            continue
        if ok1 and ok2:
            c2 = _align_stereo_pair_order(c1, c2)
            image_size = (g1.shape[1], g1.shape[0])  # (w, h)
            obj_points.append(objp.copy())
            pts_left.append(c1)
            pts_right.append(c2)
            used_names.append(pd.name)
            p1_2d = c1.reshape(-1, 2)
            area = float((p1_2d[:, 0].max() - p1_2d[:, 0].min()) * (p1_2d[:, 1].max() - p1_2d[:, 1].min()))
            if area > best_board_area:
                best_board_area = area
                sample_pair_imgs = (g1, g2, pd.name, c1.copy(), c2.copy())
            per_pair_status.append({"pair": pd.name, "ok": True, "methods": [m1, m2]})
        else:
            per_pair_status.append({
                "pair": pd.name,
                "ok": False,
                "reason": f"corners_failed(L={ok1},R={ok2})",
            })

    if len(obj_points) < 6:
        return {
            "ok": False,
            "error": f"有效双目角点对不足（当前仅 {len(obj_points)} 组，至少需要 6 组，建议 15–25 组）",
            "total_scanned": len(pair_dirs),
            "valid_detected": len(obj_points),
            "details": per_pair_status,
        }

    # Joint Stereo Calibration with HM-TD2068T-10/Q optical prior (fx=fy=833.3px for 10mm/12um lens).
    # Why joint instead of unconstrained mono + CALIB_FIX_INTRINSIC:
    # For small thermal boards held nearly parallel to the image plane, unconstrained mono
    # calibrateCamera suffers focal-length/depth degeneracy (fx can drift 2x-4x). Joint stereo
    # optimization with the optical prior & rigid (R, T) constraint eliminates this ambiguity.
    stereo_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
    joint_flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K3
    )

    def _solve_joint(op_list, pl_list, pr_list, fix_focal: bool = False):
        K1_0, D1_0 = _make_optical_prior(image_size)
        K2_0, D2_0 = _make_optical_prior(image_size)
        flags = joint_flags | (cv2.CALIB_FIX_FOCAL_LENGTH if fix_focal else 0)
        return cv2.stereoCalibrate(
            op_list,
            pl_list,
            pr_list,
            K1_0,
            D1_0,
            K2_0,
            D2_0,
            image_size,
            criteria=stereo_criteria,
            flags=flags,
        )

    def _eval_per_view_rms(op_list, pl_list, pr_list, K1_m, D1_m, K2_m, D2_m):
        errs_l, errs_r = [], []
        for op, c1_v, c2_v in zip(op_list, pl_list, pr_list):
            ok_l, rv1, tv1 = cv2.solvePnP(op, c1_v, K1_m, D1_m)
            ok_r, rv2, tv2 = cv2.solvePnP(op, c2_v, K2_m, D2_m)
            el = _per_view_reproj_error(op, c1_v, rv1, tv1, K1_m, D1_m) if ok_l else 99.0
            er = _per_view_reproj_error(op, c2_v, rv2, tv2, K2_m, D2_m) if ok_r else 99.0
            errs_l.append(el)
            errs_r.append(er)
        return errs_l, errs_r

    solver_mode = "joint_optical_prior"
    rms_st, K1, D1, K2, D2, R, T, E, F = _solve_joint(obj_points, pts_left, pts_right, fix_focal=False)

    # Sanity guard: if focal length drifted >45% from physical 10mm/12um lens (e.g. too few planar views),
    # re-solve with focal length anchored to optical prior.
    f_prior = float(_make_optical_prior(image_size)[0][0, 0])
    if not (0.55 * f_prior <= K1[0, 0] <= 1.45 * f_prior and 0.55 * f_prior <= K2[0, 0] <= 1.45 * f_prior):
        solver_mode = "joint_fixed_focal_prior"
        rms_st, K1, D1, K2, D2, R, T, E, F = _solve_joint(obj_points, pts_left, pts_right, fix_focal=True)

    errs_l, errs_r = _eval_per_view_rms(obj_points, pts_left, pts_right, K1, D1, K2, D2)

    # Optional outlier rejection if we have enough pairs (> 10)
    dropped_outliers = []
    if reject_outliers_px > 0 and len(obj_points) > 10:
        keep_idx = []
        for i in range(len(obj_points)):
            if max(errs_l[i], errs_r[i]) <= reject_outliers_px:
                keep_idx.append(i)
            else:
                dropped_outliers.append({"pair": used_names[i], "err_l": round(errs_l[i], 3), "err_r": round(errs_r[i], 3)})
        if len(keep_idx) >= 8 and len(keep_idx) < len(obj_points):
            obj_points = [obj_points[i] for i in keep_idx]
            pts_left = [pts_left[i] for i in keep_idx]
            pts_right = [pts_right[i] for i in keep_idx]
            used_names = [used_names[i] for i in keep_idx]
            rms_st, K1, D1, K2, D2, R, T, E, F = _solve_joint(
                obj_points, pts_left, pts_right, fix_focal=(solver_mode == "joint_fixed_focal_prior")
            )
            errs_l, errs_r = _eval_per_view_rms(obj_points, pts_left, pts_right, K1, D1, K2, D2)

    rms_l = float(np.sqrt(np.mean(np.square(errs_l))))
    rms_r = float(np.sqrt(np.mean(np.square(errs_r))))

    # Rectification
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, image_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0
    )

    # Compute rectified epipolar row error |y_left_rect - y_right_rect| across all corners
    dy_all = []
    for c1, c2 in zip(pts_left, pts_right):
        u1 = cv2.undistortPoints(c1, K1, D1, R=R1, P=P1).reshape(-1, 2)
        u2 = cv2.undistortPoints(c2, K2, D2, R=R2, P=P2).reshape(-1, 2)
        dy_all.append(np.abs(u1[:, 1] - u2[:, 1]))
    dy_cat = np.concatenate(dy_all)
    epi_mean = float(np.mean(dy_cat))
    epi_max = float(np.max(dy_cat))

    baseline_mm = float(np.linalg.norm(T))
    # Approximate horizontal/vertical FOV of left camera
    fx_l, fy_l = float(K1[0, 0]), float(K1[1, 1])
    hfov_deg = 2.0 * math.degrees(math.atan2(image_size[0] / 2.0, fx_l))
    vfov_deg = 2.0 * math.degrees(math.atan2(image_size[1] / 2.0, fy_l))

    # Generate rectified epipolar check image using the largest-board pair
    epipolar_img_path = out_dir / "rectified_epipolar_check.png"
    if sample_pair_imgs is not None:
        g1, g2, sname, sc1, sc2 = sample_pair_imgs
        map1x, map1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, image_size, cv2.CV_32FC1)
        map2x, map2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, image_size, cv2.CV_32FC1)
        r1 = cv2.remap(g1, map1x, map1y, cv2.INTER_LINEAR)
        r2 = cv2.remap(g2, map2x, map2y, cv2.INTER_LINEAR)
        vis = np.hstack([cv2.cvtColor(r1, cv2.COLOR_GRAY2BGR), cv2.cvtColor(r2, cv2.COLOR_GRAY2BGR)])
        for y in range(32, image_size[1], 32):
            cv2.line(vis, (0, y), (vis.shape[1] - 1, y), (0, 175, 0), 1)
        # Overlay rectified corners & highlight epipolar lines through board top/center/bottom
        rc1 = cv2.undistortPoints(sc1, K1, D1, R=R1, P=P1).reshape(-1, 2)
        rc2 = cv2.undistortPoints(sc2, K2, D2, R=R2, P=P2).reshape(-1, 2)
        for p in rc1:
            cv2.circle(vis, (int(round(p[0])), int(round(p[1]))), 2, (0, 255, 255), -1)
        for p in rc2:
            cv2.circle(vis, (int(round(p[0])) + image_size[0], int(round(p[1]))), 2, (0, 255, 255), -1)
        for idx in (0, len(rc1) // 2, len(rc1) - 1):
            y_c = int(round(rc1[idx, 1]))
            cv2.line(vis, (0, y_c), (vis.shape[1] - 1, y_c), (0, 255, 180), 1)
        cv2.putText(
            vis,
            f"Rectified Epipolar Check ({sname}) | Baseline={baseline_mm:.1f}mm | StereoRMS={rms_st:.3f}px | Mean|dy|={epi_mean:.3f}px",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(epipolar_img_path), vis)

    result = {
        "ok": True,
        "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "solver_mode": solver_mode,
        "source": source,
        "cameras": {"left": "10.21.31.212", "right": "10.21.31.211"},
        "image_size": [int(image_size[0]), int(image_size[1])],
        "board": {"cols": int(cols), "rows": int(rows), "square_mm": float(square_mm)},
        "pairs_scanned": len(pair_dirs),
        "pairs_used": len(obj_points),
        "used_pair_names": used_names,
        "dropped_outliers": dropped_outliers,
        "rms_left_px": round(float(rms_l), 4),
        "rms_right_px": round(float(rms_r), 4),
        "rms_stereo_px": round(float(rms_st), 4),
        "epipolar_mean_dy_px": round(epi_mean, 4),
        "epipolar_max_dy_px": round(epi_max, 4),
        "baseline_mm": round(baseline_mm, 3),
        "baseline_m": round(baseline_mm / 1000.0, 6),
        "left_fov_deg": [round(hfov_deg, 2), round(vfov_deg, 2)],
        "K_left": K1.tolist(),
        "D_left": D1.tolist(),
        "K_right": K2.tolist(),
        "D_right": D2.tolist(),
        "R": R.tolist(),
        "T_mm": T.tolist(),
        "E": E.tolist(),
        "F": F.tolist(),
        "R1": R1.tolist(),
        "R2": R2.tolist(),
        "P1": P1.tolist(),
        "P2": P2.tolist(),
        "Q": Q.tolist(),
        "roi_left": list(roi1),
        "roi_right": list(roi2),
        "json_path": str(out_dir / "stereo_calib.json"),
        "yaml_path": str(out_dir / "stereo_calib.yaml"),
        "epipolar_img_path": str(epipolar_img_path),
    }

    (out_dir / "stereo_calib.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_opencv_yaml(out_dir / "stereo_calib.yaml", result)
    return result


def triangulate_pixel_pair(calib: dict, u_left: float, v_left: float, u_right: float, v_right: float) -> Optional[dict]:
    """Compute 3D point (X, Y, Z) in meters in the rectified left-camera frame from a matched pixel pair."""
    K1 = np.asarray(calib["K_left"], dtype=np.float64)
    D1 = np.asarray(calib["D_left"], dtype=np.float64)
    K2 = np.asarray(calib["K_right"], dtype=np.float64)
    D2 = np.asarray(calib["D_right"], dtype=np.float64)
    R1 = np.asarray(calib["R1"], dtype=np.float64)
    R2 = np.asarray(calib["R2"], dtype=np.float64)
    P1 = np.asarray(calib["P1"], dtype=np.float64)
    P2 = np.asarray(calib["P2"], dtype=np.float64)
    Q = np.asarray(calib["Q"], dtype=np.float64)

    p1 = cv2.undistortPoints(np.array([[[u_left, v_left]]], dtype=np.float64), K1, D1, R=R1, P=P1)[0, 0]
    p2 = cv2.undistortPoints(np.array([[[u_right, v_right]]], dtype=np.float64), K2, D2, R=R2, P=P2)[0, 0]
    disp = float(p1[0] - p2[0])
    dy = float(abs(p1[1] - p2[1]))
    if disp <= 0.5:
        return None
    vec = Q @ np.array([p1[0], p1[1], disp, 1.0], dtype=np.float64)
    xyz_mm = vec[:3] / vec[3]
    xyz_m = xyz_mm / 1000.0
    return {
        "xyz_m": [round(float(xyz_m[0]), 4), round(float(xyz_m[1]), 4), round(float(xyz_m[2]), 4)],
        "depth_m": round(float(xyz_m[2]), 4),
        "disparity_rect_px": round(disp, 2),
        "epipolar_dy_px": round(dy, 2),
    }


def main():
    p = argparse.ArgumentParser(description="Thermal Stereo Chessboard Calibration")
    p.add_argument("--data-dir", required=True, help="Directory containing captured calibration pairs")
    p.add_argument("--cols", type=int, default=9, help="Chessboard inner corners per row (columns)")
    p.add_argument("--rows", type=int, default=6, help="Chessboard inner corners per column (rows)")
    p.add_argument("--square-mm", type=float, default=50.0, help="Square edge length in millimeters")
    p.add_argument("--out-dir", default=".", help="Output directory for stereo_calib.json/.yaml & check image")
    p.add_argument("--source", choices=["temp", "p2p", "rtsp"], default="temp")
    p.add_argument("--no-clahe", action="store_true")
    p.add_argument("--outlier-px", type=float, default=1.5)
    args = p.parse_args()

    res = run_stereo_calibration(
        Path(args.data_dir),
        cols=args.cols,
        rows=args.rows,
        square_mm=args.square_mm,
        out_dir=Path(args.out_dir),
        source=args.source,
        use_clahe=not args.no_clahe,
        reject_outliers_px=args.outlier_px,
    )
    print(json.dumps(
        {k: res.get(k) for k in [
            "ok", "error", "pairs_scanned", "pairs_used", "dropped_outliers",
            "rms_left_px", "rms_right_px", "rms_stereo_px",
            "epipolar_mean_dy_px", "epipolar_max_dy_px",
            "baseline_mm", "left_fov_deg", "json_path", "yaml_path", "epipolar_img_path"
        ] if k in res},
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
