import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing.backprojection.depth_backprojection import (
    backproject_pixels,
    validate_intrinsics,
)
from preprocessing.pose.pose_normalization import (
    compute_cyclotorsion_rotation,
    compute_scale,
    compute_t_pose,
)

def test_relative_3d_positioning():
    # 1. Test camera intrinsics
    K = np.array([
        [1000.0, 0.0, 960.0],
        [0.0, 1000.0, 540.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    validate_intrinsics(K)

    # 2. Synthetic object pixel at principal point with depth = 2.0m
    pixels = np.array([[960.0, 540.0]], dtype=np.float64)
    depths = np.array([2.0], dtype=np.float64)
    p_cam = backproject_pixels(pixels, depths, K)
    assert np.allclose(p_cam, [[0.0, 0.0, 2.0]]), f"Unexpected p_cam: {p_cam}"

    # 3. Synthetic pose with head at [0, 0, 2.0]
    dummy_pose = np.zeros((30, 3), dtype=np.float64)
    # Head joints 24-29 centered at [0, 0, 2.0]
    dummy_pose[24:30] = np.array([0.0, 0.0, 2.0])
    dummy_pose[24, 0] = -0.1
    dummy_pose[28, 0] = 0.1  # head width = 0.2m -> scale = 5.0

    t_pose = compute_t_pose(dummy_pose)
    scale = compute_scale(dummy_pose)
    R_cyclo = compute_cyclotorsion_rotation(t_pose)

    assert np.allclose(t_pose, [0.0, 0.0, 2.0])
    assert np.isclose(scale, 5.0)

    # Since object is at [0, 0, 2.0] and head is at [0, 0, 2.0],
    # relative position should be [0, 0, 0]
    centered = p_cam.astype(np.float64) - t_pose
    p_rel = scale * (R_cyclo @ centered.T).T
    assert np.allclose(p_rel, [[0.0, 0.0, 0.0]], atol=1e-5), f"Unexpected p_rel: {p_rel}"

    # 4. If object is at [0.2, 0, 2.0] (0.2m to the right)
    p_cam_offset = np.array([[0.2, 0.0, 2.0]], dtype=np.float64)
    centered_offset = p_cam_offset - t_pose
    p_rel_offset = scale * (R_cyclo @ centered_offset.T).T
    # 0.2m * scale (5.0) = 1.0 normalized unit
    assert np.allclose(p_rel_offset, [[1.0, 0.0, 0.0]], atol=1e-5), f"Unexpected offset: {p_rel_offset}"

    print("ALL 3D RELATIVE POSITIONING TESTS PASSED.")

if __name__ == "__main__":
    test_relative_3d_positioning()

