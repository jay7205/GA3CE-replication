import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing.backprojection.depth_backprojection import (
    backproject_pixels,
    representative_mask_point,
    validate_intrinsics,
)
from preprocessing.pose.pose_normalization import (
    compute_cyclotorsion_rotation,
    compute_scale,
    compute_t_pose,
)

MASKS_PATH = ROOT / "data" / "intermediate" / "object_masks.npz"
DEPTH_PATH = ROOT / "data" / "intermediate" / "depth_output.npz"
POSE_PATH = ROOT / "data" / "intermediate" / "metrabs_output.npz"
OUTPUT_PATH = ROOT / "data" / "intermediate" / "object_context_3d.npz"


def get_default_intrinsics(height: int, width: int) -> np.ndarray:
    """
    Construct default pinhole intrinsics assuming standard FOV (~60 deg)
    when explicit camera calibration is not provided.
    f ~ max(H, W), cx = W / 2, cy = H / 2.
    """
    f = float(max(height, width))
    cx = float(width) / 2.0
    cy = float(height) / 2.0
    return np.array([
        [f, 0.0, cx],
        [0.0, f, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def main():
    if not MASKS_PATH.is_file():
        raise FileNotFoundError(f"Missing masks: {MASKS_PATH}")
    if not DEPTH_PATH.is_file():
        raise FileNotFoundError(f"Missing depth: {DEPTH_PATH}")

    with np.load(MASKS_PATH) as data:
        masks = data["masks"].astype(bool)
        boxes = data["boxes_xywh"].astype(np.float32)
        areas = data["areas"].astype(np.int32)

    with np.load(DEPTH_PATH) as data:
        depth_map = data["depth"].astype(np.float32)

    if masks.shape[1:] != depth_map.shape:
        raise ValueError(
            f"Mask/depth mismatch: {masks.shape[1:]} vs {depth_map.shape}"
        )

    height, width = depth_map.shape
    intrinsics = get_default_intrinsics(height, width)
    validate_intrinsics(intrinsics)

    records = []
    for region_id, mask in enumerate(masks):
        try:
            pixel_xy, median_depth, valid_count = representative_mask_point(
                mask,
                depth_map,
            )
        except ValueError:
            continue

        records.append({
            "region_id": region_id,
            "pixel_xy": pixel_xy,
            "median_depth": median_depth,
            "valid_pixels": valid_count,
        })

    if not records:
        raise RuntimeError("No valid object regions were found")

    region_ids = np.asarray([r["region_id"] for r in records], dtype=np.int32)
    pixels_xy = np.asarray([r["pixel_xy"] for r in records], dtype=np.float32)
    median_depths = np.asarray([r["median_depth"] for r in records], dtype=np.float32)
    valid_pixels = np.asarray([r["valid_pixels"] for r in records], dtype=np.int32)

    # Backproject representative points to camera 3D space: (N_objects, 3)
    positions_3d_cam = backproject_pixels(pixels_xy, median_depths, intrinsics)

    output = {
        "region_ids": region_ids,
        "pixels_xy": pixels_xy,
        "median_depths": median_depths,
        "valid_pixels": valid_pixels,
        "boxes_xywh": boxes[region_ids],
        "areas": areas[region_ids],
        "camera_intrinsics": intrinsics.astype(np.float32),
        "positions_3d_cam": positions_3d_cam,
    }

    # Transform into subject-relative 3D coordinates if poses exist
    if POSE_PATH.is_file():
        with np.load(POSE_PATH) as pose_data:
            poses3d = pose_data["poses3d"].astype(np.float64)  # (N_humans, 30, 3)

        num_subjects = len(poses3d)
        positions_3d_relative = []

        for j in range(num_subjects):
            t_pose = compute_t_pose(poses3d[j])
            scale = compute_scale(poses3d[j])
            R_cyclo = compute_cyclotorsion_rotation(t_pose)

            # GA3CE paper normalization:
            # P_rel = scale * R_cyclo @ (P_obj_cam - t_pose)
            centered = positions_3d_cam.astype(np.float64) - t_pose
            rotated = (R_cyclo @ centered.T).T
            rel_pos = (scale * rotated).astype(np.float32)
            positions_3d_relative.append(rel_pos)

        # Shape: (N_humans, N_objects, 3)
        output["positions_3d_relative"] = np.asarray(positions_3d_relative, dtype=np.float32)
        print(f"Computed relative 3D object positions for {num_subjects} subjects.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_PATH, **output)

    print()
    print("3D object context construction complete.")
    print("Valid regions:", len(records))
    print("Positions 3D (cam) shape:", positions_3d_cam.shape)
    if "positions_3d_relative" in output:
        print("Positions 3D (relative) shape:", output["positions_3d_relative"].shape)
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
