import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ga3ce.models.view_estimator import GAFAViewEstimator
from preprocessing.pose.head_crop import get_head_box_from_keypoints, crop_head_image


def test_view_estimator():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing GAFAViewEstimator on device: {device}")

    estimator = GAFAViewEstimator(device=device)

    # 1. Synthetic image test
    dummy_img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    v_pred = estimator.estimate_from_head_crops([dummy_img, dummy_img])

    assert v_pred.shape == (2, 3), f"Expected shape (2, 3), got {v_pred.shape}"
    norms = torch.linalg.vector_norm(v_pred, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), "Norm is not 1.0"
    assert torch.isfinite(v_pred).all(), "v_pred contains non-finite values"

    print("Synthetic crop prediction passed. Norms:", norms.cpu().numpy())

    # 2. Keypoint crop test
    img_h, img_w = 1080, 1920
    dummy_pose_2d = np.zeros((30, 2), dtype=np.float32)
    # Put head keypoints 24-29 around center (960, 300)
    for idx in range(24, 30):
        dummy_pose_2d[idx] = [960.0 + (idx - 26) * 10, 300.0 + (idx - 26) * 5]

    box = get_head_box_from_keypoints(dummy_pose_2d, (img_h, img_w))
    assert box[0] < box[2] and box[1] < box[3], f"Invalid box: {box}"
    print(f"Keypoint box computed: {box}")

    print("ALL VIEW ESTIMATOR TESTS PASSED.")


if __name__ == "__main__":
    test_view_estimator()
