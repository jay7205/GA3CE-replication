import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ga3ce.visualization.gaze_renderer import project_3d_to_2d, draw_3d_gaze_ray


def test_gaze_renderer():
    K = np.array([
        [1000.0, 0.0, 960.0],
        [0.0, 1000.0, 540.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # 1. Point at principal point [0, 0, 2000] mm -> should project to (960, 540)
    pt = np.array([0.0, 0.0, 2000.0])
    u, v = project_3d_to_2d(pt, K)
    assert u == 960 and v == 540, f"Expected (960, 540), got ({u}, {v})"

    # 2. Point behind camera Z <= 0 -> should return None
    pt_behind = np.array([0.0, 0.0, -100.0])
    assert project_3d_to_2d(pt_behind, K) is None

    # 3. Test draw on blank canvas
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    head_pos = np.array([0.0, 0.0, 2000.0])
    gaze_dir = np.array([0.0, 0.0, 1.0]) # looking straight forward
    out = draw_3d_gaze_ray(canvas, head_pos, gaze_dir, K)
    assert out.shape == (1080, 1920, 3)

    print("ALL GAZE RENDERER TESTS PASSED.")


if __name__ == "__main__":
    test_gaze_renderer()
