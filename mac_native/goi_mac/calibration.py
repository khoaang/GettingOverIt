import cv2
import numpy as np

from .geometry import checked_transform, rotation_error


def intrinsics_from_images(paths, cols, rows, square_m):
    if cols < 3 or rows < 3 or square_m <= 0:
        raise ValueError("Invalid chessboard inner-corner dimensions or square size")
    objects = np.zeros((rows*cols, 3), np.float32)
    objects[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)*square_m
    object_points, image_points, used = [], [], []
    size = None
    for path in paths:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Cannot read {path}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        current = (gray.shape[1], gray.shape[0])
        if size is not None and current != size:
            raise ValueError("All calibration photos must have the same resolution")
        size = current
        ok, points = cv2.findChessboardCornersSB(gray, (cols, rows))
        if ok:
            object_points.append(objects)
            image_points.append(points)
            used.append(str(path))
    if len(used) < 12:
        raise ValueError(f"Only {len(used)} usable chessboard images; need >=12 diverse views")
    rms, K, dist, _, _ = cv2.calibrateCamera(object_points, image_points, size, None, None)
    if not np.isfinite(rms) or rms > 1.5:
        raise ValueError(f"Intrinsics reprojection RMS too large: {rms:.3f} px")
    return {"K": K.tolist(), "dist": dist.ravel().tolist(), "image_size": list(size),
            "rms_px": float(rms), "images": used, "square_m": square_m}


def teach_rail(first, second, margin, known_distance=None):
    if not first.get("calibration_id") or first["calibration_id"] != second.get("calibration_id"):
        raise ValueError("Rail endpoints must use the same camera/hand-eye/tag calibration")
    A, B = checked_transform(first["T_W_B"]), checked_transform(second["T_W_B"])
    d = B[:3, 3]-A[:3, 3]
    length = float(np.linalg.norm(d))
    if length < .10 or length <= 2*margin:
        raise ValueError("Teach a rail segment of at least 100 mm with space for margins")
    if rotation_error(A[:3, :3], B[:3, :3]) > np.deg2rad(5):
        raise ValueError("Base orientation changed across rail endpoints")
    if known_distance is not None and abs(length-known_distance) > .005:
        raise ValueError("Camera distance differs from ruler by more than 5 mm; check calibration")
    return {"origin_W_m": A[:3, 3].tolist(), "direction_W": (d/length).tolist(),
            "R_W_B": A[:3, :3].tolist(), "s_min_m": 0.0, "s_max_m": length,
            "max_cross_track_m": .01, "max_rotation_deg": 5,
            "calibration_id": first["calibration_id"], "ruler_distance_m": known_distance}
