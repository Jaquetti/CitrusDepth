#!/usr/bin/env python3
"""
LiDAR-only Depth Dataset Generator — CitrusFarm
=============================================
Gera dataset para depth estimation com:
  - INPUT:  ZED 2i left RGB (rectified)
  - GT:     Depth sparse projetada do LiDAR (Velodyne) no frame da ZED
  - MASK:   mask_valid_lidar (pixels supervisionados)

Além disso faz sanity-check LiDAR vs ZED (opcional) para confirmar alinhamento.

Saída (outdir):
  rgb/frame_XXXXXX.png                    (BGR)
  depth_lidar/frame_XXXXXX.png            (uint16, milímetros; 0 = inválido)
  mask_valid_lidar/frame_XXXXXX.png       (uint8, 0/255)
  overlay_lidar/frame_XXXXXX.png          (RGB + pontos coloridos pelo depth)
  (opcional) sanity/...                   (mapa de erro LiDAR vs ZED)

Requisitos:
  pip install rosbags numpy opencv-python pyyaml

Exemplo:
  python3 create_dataset.py \
    --base-bag /dados/base_2023-07-18.bag \
    --zed-bag  /dados/zed_2023-07-18.bag \
    --kalibr-yaml calibration/01-multi-cam-result.yaml \
    --lidar-cam-txt calibration/03-lidar-cam-result.txt \
    --outdir /dados/citrus_lidar_dataset \
    --invert-lidar-cam \
    --max-frames 20000 \
    --max-dt-ms 50 \
    --lidar-window-ms 120
"""

import argparse
import bisect
import re
from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbags.highlevel import AnyReader


# ===================== time helpers =====================

def nearest_idx(sorted_ts, t):
    i = bisect.bisect_left(sorted_ts, t)
    if i <= 0:
        return 0
    if i >= len(sorted_ts):
        return len(sorted_ts) - 1
    return i - 1 if (t - sorted_ts[i - 1]) <= (sorted_ts[i] - t) else i


def gather_indices_in_window(sorted_ts, t0, half_window_ns):
    lo = t0 - half_window_ns
    hi = t0 + half_window_ns
    a = bisect.bisect_left(sorted_ts, lo)
    b = bisect.bisect_right(sorted_ts, hi)
    return a, b


# ===================== math helpers =====================

def quat_to_R(qx, qy, qz, qw):
    x, y, z, w = qx, qy, qz, qw
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz),     2 * (xy - wz),     2 * (xz + wy)],
        [    2 * (xy + wz), 1 - 2 * (xx + zz),     2 * (yz - wx)],
        [    2 * (xz - wy),     2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], dtype=np.float64)


def T_from_R_t(R, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


# ===================== calibration =====================

def load_lidar_cam_extrinsic(txt_path: Path):
    """
    Parse "x, y, z, qx, qy, qz, qw = ..." from CitrusFarm 03-lidar-cam-result.txt
    Returns a 4x4 transform as written in the file (convention can differ).
    """
    s = txt_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"x,\s*y,\s*z,\s*qx,\s*qy,\s*qz,\s*qw\s*=\s*([^\n#]+)", s, re.I)
    if not m:
        raise ValueError(f"Could not parse lidar-cam extrinsic: {txt_path}")
    nums = [float(x.strip()) for x in m.group(1).split(",")]
    x, y, z, qx, qy, qz, qw = nums
    R = quat_to_R(qx, qy, qz, qw)
    t = np.array([x, y, z], dtype=np.float64)
    return T_from_R_t(R, t)


def load_kalibr_multicam(yaml_path: Path):
    """
    Load Kalibr multi-cam yaml.
    Returns dict camX -> info including T_cn_cnm1 (4x4) where points go:
      cam(n-1) -> cam(n)
    """
    y = yaml.safe_load(yaml_path.read_text(encoding="utf-8", errors="ignore"))
    cams = {}
    for key in sorted(y.keys()):
        if not key.startswith("cam"):
            continue
        cam = y[key]
        cams[key] = {
            "intrinsics": np.array(cam["intrinsics"], dtype=np.float64),
            "distortion_coeffs": np.array(cam.get("distortion_coeffs", []), dtype=np.float64),
            "resolution": tuple(cam["resolution"]),
            "rostopic": cam.get("rostopic", ""),
            "distortion_model": cam.get("distortion_model", "radtan"),
            "T_cn_cnm1": np.array(cam.get("T_cn_cnm1", np.eye(4)), dtype=np.float64),
        }
    return cams


def find_zed_left_key(cams):
    for k, info in cams.items():
        t = (info.get("rostopic") or "").lower()
        if "zed" in t and "left" in t:
            return k
    return "cam1"


def compute_T_zed_lidar(cams, T_txt, invert_lidar_cam: bool):
    """
    Build T_zed_left<-lidar by chaining:
      cam0 (Blackfly) -> ... -> ZED left (from Kalibr T_cn_cnm1 chain)
    and combining with LiDAR<->Blackfly transform from txt.

    In CitrusFarm, you usually need --invert-lidar-cam.
    """
    T_blackfly_lidar = inv_T(T_txt) if invert_lidar_cam else T_txt

    zed_left_key = find_zed_left_key(cams)
    cam_idx = int(zed_left_key.replace("cam", ""))

    T_zed_blackfly = np.eye(4, dtype=np.float64)
    for i in range(1, cam_idx + 1):
        T_zed_blackfly = cams[f"cam{i}"]["T_cn_cnm1"] @ T_zed_blackfly

    T_zed_lidar = T_zed_blackfly @ T_blackfly_lidar
    return T_zed_lidar, zed_left_key


# ===================== ROS decoders =====================

def decode_ros_image(msg):
    h, w = int(msg.height), int(msg.width)
    enc = msg.encoding.lower()

    if enc == "32fc1":
        return np.frombuffer(msg.data, dtype=np.float32).reshape(h, w).copy()

    if enc in ("8uc1", "mono8"):
        return np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w).copy()

    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if enc == "bgr8":
        return raw.reshape(h, w, 3).copy()
    if enc == "rgb8":
        return cv2.cvtColor(raw.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(raw.reshape(h, w, 4), cv2.COLOR_BGRA2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(raw.reshape(h, w, 4), cv2.COLOR_RGBA2BGR)

    raise ValueError(f"Unsupported encoding: {msg.encoding}")


def parse_pointcloud2_xyz(msg):
    field_map = {f.name: f.offset for f in msg.fields}
    if not all(k in field_map for k in ("x", "y", "z")):
        raise ValueError("PointCloud2 does not have x/y/z fields")
    offx, offy, offz = field_map["x"], field_map["y"], field_map["z"]
    step = msg.point_step
    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(-1, step)
    x = buf[:, offx:offx + 4].view(np.float32).reshape(-1)
    y = buf[:, offy:offy + 4].view(np.float32).reshape(-1)
    z = buf[:, offz:offz + 4].view(np.float32).reshape(-1)
    pts = np.stack([x, y, z], axis=1)
    ok = np.isfinite(pts).all(axis=1)
    return pts[ok]


# ===================== projection =====================

def project_lidar_to_rectified_image(pts_lidar, K_rect, T_cam_lidar, width, height, zmin=0.3, zmax=80.0):
    """
    Project LiDAR points to rectified camera image (no distortion).
    Returns (u,v,z_cam) where z_cam is depth in meters.
    """
    R = T_cam_lidar[:3, :3]
    t = T_cam_lidar[:3, 3]

    Xl = pts_lidar.T.astype(np.float64)  # (3,N)
    Xc = (R @ Xl) + t.reshape(3, 1)      # (3,N)
    z = Xc[2, :].astype(np.float32)

    front = (z > zmin) & (z < zmax)
    Xc = Xc[:, front]
    z = z[front]
    if Xc.shape[1] == 0:
        return np.empty((0,), np.float32), np.empty((0,), np.float32), np.empty((0,), np.float32)

    x = Xc[0, :] / z
    y = Xc[1, :] / z

    u = (K_rect[0, 0] * x + K_rect[0, 2]).astype(np.float32)
    v = (K_rect[1, 1] * y + K_rect[1, 2]).astype(np.float32)

    inside = (u >= 0) & (u < (width - 1)) & (v >= 0) & (v < (height - 1))
    return u[inside], v[inside], z[inside]


def build_lidar_depth_zbuffer(u, v, z, width, height):
    """
    Build sparse depth map using z-buffer (keep nearest depth per pixel).
    depth: float32 meters, NaN invalid.
    """
    depth = np.full((height, width), np.nan, dtype=np.float32)
    if len(z) == 0:
        return depth

    ui = np.round(u).astype(np.int32)
    vi = np.round(v).astype(np.int32)
    ok = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height) & np.isfinite(z)
    ui = ui[ok]
    vi = vi[ok]
    z = z[ok].astype(np.float32)
    if ui.size == 0:
        return depth

    idx = vi * width + ui
    flat = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(flat, idx, z)
    flat[flat == np.inf] = np.nan
    return flat.reshape(height, width)


# ===================== optional sanity (LiDAR vs ZED) =====================

def sanity_check_depth(lidar_depth, zed_depth, zmax=80.0, range_min=None, range_max=None):
    mask = (
        np.isfinite(lidar_depth) & np.isfinite(zed_depth) &
        (lidar_depth > 0) & (zed_depth > 0) &
        (lidar_depth < zmax) & (zed_depth < zmax)
    )
    if range_min is not None:
        mask &= (lidar_depth >= float(range_min))
    if range_max is not None:
        mask &= (lidar_depth <= float(range_max))

    n = int(mask.sum())
    if n < 200:
        return None, mask

    ld = lidar_depth[mask]
    zd = zed_depth[mask]
    abs_err = np.abs(ld - zd)
    rel_err = abs_err / np.maximum(ld, 1e-6)

    mae = abs_err.mean()
    median = np.median(abs_err)
    rmse = np.sqrt((abs_err ** 2).mean())
    rel_mean = rel_err.mean()

    p95 = np.percentile(abs_err, 95)
    p99 = np.percentile(abs_err, 99)
    pct_05m = (abs_err < 0.5).mean() * 100
    pct_10p = (rel_err < 0.10).mean() * 100

    return {
        "n": n,
        "mae": float(mae),
        "median": float(median),
        "rmse": float(rmse),
        "rel_mean": float(rel_mean),
        "p95": float(p95),
        "p99": float(p99),
        "pct_<0.5m": float(pct_05m),
        "pct_<10%": float(pct_10p),
    }, mask


def save_error_debug(outdir: Path, tag: str, rgb, lidar_depth, zed_depth, mask):
    err = np.full_like(lidar_depth, np.nan, dtype=np.float32)
    err[mask] = np.abs(lidar_depth[mask] - zed_depth[mask])

    vis = np.zeros_like(err, dtype=np.float32)
    valid = np.isfinite(err)
    vis[valid] = np.clip(err[valid] / 5.0, 0, 1)

    cm = cv2.applyColorMap((vis * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    cm[~valid] = 0
    overlay = cv2.addWeighted(rgb, 0.6, cm, 0.4, 0)

    (outdir / "sanity").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outdir / "sanity" / f"{tag}_error_colormap.png"), cm)
    cv2.imwrite(str(outdir / "sanity" / f"{tag}_error_overlay.png"), overlay)


# ===================== IO helpers =====================

def save_depth_png_mm(depth_m, path_png: Path):
    depth_mm = np.where(np.isfinite(depth_m), np.clip(depth_m * 1000.0, 0, 65535), 0).astype(np.uint16)
    cv2.imwrite(str(path_png), depth_mm)


def save_mask_png(mask_bool, path_png: Path):
    cv2.imwrite(str(path_png), (mask_bool.astype(np.uint8) * 255))


def overlay_lidar_points(rgb_bgr, u, v, z, zmin=0.3, zmax=40.0):
    img = rgb_bgr.copy()
    if len(u) == 0:
        return img
    zn = np.clip((z - zmin) / (zmax - zmin), 0, 1)
    cmap = cv2.applyColorMap((zn * 255).astype(np.uint8).reshape(1, -1), cv2.COLORMAP_TURBO)[0]
    for i in range(len(u)):
        color = tuple(int(c) for c in cmap[i])
        cv2.circle(img, (int(round(u[i])), int(round(v[i]))), 2, color, -1)
    return img


# ===================== main =====================

def main():
    ap = argparse.ArgumentParser(description="LiDAR-only depth dataset generator (CitrusFarm)")

    ap.add_argument("--base-bag", required=True, help="base_*.bag (LiDAR)")
    ap.add_argument("--zed-bag", required=True, help="zed_*.bag (ZED RGB + optional depth)")
    ap.add_argument("--kalibr-yaml", required=True, help="01-multi-cam-result.yaml")
    ap.add_argument("--lidar-cam-txt", required=True, help="03-lidar-cam-result.txt")

    ap.add_argument("--lidar-topic", default="/velodyne_points")
    ap.add_argument("--zed-rgb-topic", default="/zed2i/zed_node/left/image_rect_color")

    # optional sanity topics
    ap.add_argument("--zed-depth-topic", default="/zed2i/zed_node/depth/depth_registered")
    ap.add_argument("--zed-left-camera-info", default="/zed2i/zed_node/left/camera_info")
    ap.add_argument("--zed-depth-camera-info", default="/zed2i/zed_node/depth/camera_info")

    ap.add_argument("--outdir", default="citrus_lidar_dataset")
    ap.add_argument("--max-frames", type=int, default=5000)
    ap.add_argument("--max-dt-ms", type=float, default=50.0, help="Max |t_rgb - t_lidar| to accept (ms)")
    ap.add_argument("--lidar-window-ms", type=float, default=120.0, help="Accumulate LiDAR within this window (ms)")

    ap.add_argument("--zmin", type=float, default=0.3)
    ap.add_argument("--zmax", type=float, default=80.0)

    ap.add_argument("--invert-lidar-cam", action="store_true",
                    help="Invert lidar-cam txt transform before chaining (CitrusFarm needs this).")

    # sanity options
    ap.add_argument("--sanity", action="store_true", help="Enable LiDAR vs ZED sanity metrics + debug saves")
    ap.add_argument("--sanity-every", type=int, default=20)
    ap.add_argument("--sanity-range-min", type=float, default=None, help="Only evaluate in this LiDAR depth min (m)")
    ap.add_argument("--sanity-range-max", type=float, default=None, help="Only evaluate in this LiDAR depth max (m)")
    ap.add_argument("--sanity-save-rmse-thresh", type=float, default=3.0, help="Save debug if RMSE >= thresh")

    args = ap.parse_args()

    out = Path(args.outdir)
    for sub in ("rgb", "depth_lidar", "mask_valid_lidar", "overlay_lidar"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if args.sanity:
        (out / "sanity").mkdir(parents=True, exist_ok=True)

    max_dt_ns = int(args.max_dt_ms * 1e6)
    half_window_ns = int((args.lidar_window_ms * 1e6) / 2)

    # ---- load calibration
    T_txt = load_lidar_cam_extrinsic(Path(args.lidar_cam_txt))
    cams = load_kalibr_multicam(Path(args.kalibr_yaml))
    T_zed_lidar, zed_left_key = compute_T_zed_lidar(cams, T_txt, invert_lidar_cam=args.invert_lidar_cam)

    print(f"[calib] ZED left key: {zed_left_key} topic={cams[zed_left_key]['rostopic']}")
    print(f"[calib] Using --invert-lidar-cam={args.invert_lidar_cam}")
    print(f"[calib] T_zed_left<-lidar:\n{T_zed_lidar}")
    print(f"[calib] det(R)={np.linalg.det(T_zed_lidar[:3,:3]):.6f}")

    # ---- load LiDAR scans
    base_bag = Path(args.base_bag)
    lidar_ts, lidar_pts = [], []
    print("\n[Index] Loading LiDAR scans...")
    with AnyReader([base_bag]) as rbase:
        con_l = [c for c in rbase.connections if c.topic == args.lidar_topic]
        if not con_l:
            raise SystemExit(f"LiDAR topic not found: {args.lidar_topic}")
        for c, ts, raw in rbase.messages(connections=con_l):
            msg = rbase.deserialize(raw, c.msgtype)
            lidar_ts.append(ts)
            lidar_pts.append(parse_pointcloud2_xyz(msg))

    order = np.argsort(lidar_ts)
    lidar_ts = [lidar_ts[i] for i in order]
    lidar_pts = [lidar_pts[i] for i in order]
    print(f"  LiDAR scans: {len(lidar_ts)}")

    # ---- optional: index ZED depth
    zed_bag = Path(args.zed_bag)
    zed_depth_ts, zed_depth_raw = [], []
    if args.sanity:
        print("\n[Index] Indexing ZED depth...")
        with AnyReader([zed_bag]) as rzed:
            con_d = [c for c in rzed.connections if c.topic == args.zed_depth_topic]
            for c, ts, raw in rzed.messages(connections=con_d):
                zed_depth_ts.append(ts)
                zed_depth_raw.append((c.msgtype, raw))
        print(f"  ZED depth frames: {len(zed_depth_ts)}")

    # ---- rectified K from camera_info
    print("\n[Calib] Getting rectified K from camera_info...")
    zed_K_rect = None
    with AnyReader([zed_bag]) as rzed:
        ci_topics = (args.zed_left_camera_info, args.zed_depth_camera_info)
        con_ci = [c for c in rzed.connections if c.topic in ci_topics]
        for c, ts, raw in rzed.messages(connections=con_ci):
            ci = rzed.deserialize(raw, c.msgtype)
            K = None
            if hasattr(ci, "p") and len(ci.p) == 12:
                P = np.array(ci.p, dtype=np.float64).reshape(3, 4)
                K = P[:3, :3]
            elif hasattr(ci, "k") and len(ci.k) == 9:
                K = np.array(ci.k, dtype=np.float64).reshape(3, 3)
            if K is not None and K[0, 0] > 0 and K[1, 1] > 0:
                zed_K_rect = K
                print(f"  ✓ Using camera_info from {c.topic}:\n{zed_K_rect}")
                break

    if zed_K_rect is None:
        fu, fv, cu, cv = cams[zed_left_key]["intrinsics"][:4]
        zed_K_rect = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]], dtype=np.float64)
        print(f"  ⚠ camera_info not found; fallback Kalibr K:\n{zed_K_rect}")

    # ---- process RGB frames
    print("\n[Run] Processing ZED RGB frames...")
    saved = skipped = 0

    with AnyReader([zed_bag]) as rzed:
        con_rgb = [c for c in rzed.connections if c.topic == args.zed_rgb_topic]
        if not con_rgb:
            raise SystemExit(f"ZED RGB topic not found: {args.zed_rgb_topic}")

        for c_rgb, ts_rgb, raw_rgb in rzed.messages(connections=con_rgb):
            if saved >= args.max_frames:
                break

            # LiDAR window around RGB timestamp
            a, b = gather_indices_in_window(lidar_ts, ts_rgb, half_window_ns)
            if a >= b:
                j = nearest_idx(lidar_ts, ts_rgb)
                if abs(ts_rgb - lidar_ts[j]) > max_dt_ns:
                    skipped += 1
                    continue
                pts_all = lidar_pts[j]
            else:
                j = nearest_idx(lidar_ts, ts_rgb)
                if abs(ts_rgb - lidar_ts[j]) > max_dt_ns:
                    skipped += 1
                    continue
                pts_all = np.concatenate(lidar_pts[a:b], axis=0)

            # RGB
            rgb_msg = rzed.deserialize(raw_rgb, c_rgb.msgtype)
            rgb = decode_ros_image(rgb_msg)
            h, w = rgb.shape[:2]

            # project LiDAR -> ZED
            u, v, z = project_lidar_to_rectified_image(
                pts_all, zed_K_rect, T_zed_lidar, w, h, zmin=args.zmin, zmax=args.zmax
            )
            lidar_depth = build_lidar_depth_zbuffer(u, v, z, w, h)

            # build mask_valid_lidar
            mask_lidar = np.isfinite(lidar_depth) & (lidar_depth > 0) & (lidar_depth < args.zmax)

            # optional sanity vs ZED depth
            if args.sanity and zed_depth_ts:
                j_zd = nearest_idx(zed_depth_ts, ts_rgb)
                if abs(ts_rgb - zed_depth_ts[j_zd]) <= max_dt_ns:
                    mt, rd = zed_depth_raw[j_zd]
                    zd_msg = rzed.deserialize(rd, mt)
                    zed_depth = decode_ros_image(zd_msg).astype(np.float32)
                    zed_depth[~np.isfinite(zed_depth)] = np.nan
                    zed_depth[(zed_depth <= 0) | (zed_depth > args.zmax)] = np.nan
                    if zed_depth.shape != (h, w):
                        zed_depth = cv2.resize(zed_depth, (w, h), interpolation=cv2.INTER_NEAREST)

                    metrics, overlap_mask = sanity_check_depth(
                        lidar_depth, zed_depth, zmax=args.zmax,
                        range_min=args.sanity_range_min,
                        range_max=args.sanity_range_max
                    )
                    if metrics is not None and saved % max(1, args.sanity_every) == 0:
                        rmin = args.sanity_range_min
                        rmax = args.sanity_range_max
                        rtxt = ""
                        if rmin is not None or rmax is not None:
                            rtxt = f"  range=[{rmin if rmin is not None else '-inf'},{rmax if rmax is not None else 'inf'}]"
                        print(
                            f"[Sanity]{rtxt} overlap={metrics['n']}  "
                            f"MAE={metrics['mae']:.3f}m  Med={metrics['median']:.3f}m  "
                            f"RMSE={metrics['rmse']:.3f}m  RelMean={metrics['rel_mean']:.3f}  "
                            f"P95={metrics['p95']:.3f}m  P99={metrics['p99']:.3f}m  "
                            f"<0.5m={metrics['pct_<0.5m']:.1f}%  <10%={metrics['pct_<10%']:.1f}%"
                        )
                        if metrics["rmse"] >= args.sanity_save_rmse_thresh:
                            tag_dbg = f"frame_{saved:06d}"
                            save_error_debug(out, tag_dbg, rgb, lidar_depth, zed_depth, overlap_mask)

            # save outputs
            tag = f"{Path(args.base_bag).stem}_frame_{saved:06d}.png"
            cv2.imwrite(str(out / "rgb" / tag), rgb)
            save_depth_png_mm(lidar_depth, out / "depth_lidar" / tag)
            save_mask_png(mask_lidar, out / "mask_valid_lidar" / tag)

            vis = overlay_lidar_points(rgb, u, v, z, zmin=max(args.zmin, 0.3), zmax=min(args.zmax, 40.0))
            cv2.imwrite(str(out / "overlay_lidar" / tag), vis)

            if saved % 50 == 0:
                total = h * w
                print(f"  Frame {saved:04d}: "
                      f"lidar={np.isfinite(lidar_depth).sum()/total*100:.2f}% "
                      f"mask={mask_lidar.sum()/total*100:.2f}%")

            saved += 1

    print(f"\nDone! saved={saved} skipped={skipped}")
    print(f"Dataset: {out}")
    print("Training recommended with: rgb/ + depth_lidar/ + mask_valid_lidar/")


if __name__ == "__main__":
    main()
