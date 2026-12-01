from typing import Optional, Tuple
import numpy as np
from PIL import Image


def get_head_box_from_keypoints(
    pose_2d: np.ndarray,
    image_shape: Tuple[int, int],
    expand_ratio: float = 1.3,
) -> Tuple[int, int, int, int]:
    """
    Computes head bounding box [x_min, y_min, x_max, y_max] from MeTRAbs 2D head keypoints (joints 24-29).
    
    pose_2d: (30, 2) or (N, 2) image pixel coordinates
    image_shape: (height, width)
    expand_ratio: expansion factor around head keypoints for context
    """
    height, width = image_shape
    head_indices = [24, 25, 26, 27, 28, 29]
    head_pts = pose_2d[head_indices]

    x_min, y_min = np.min(head_pts, axis=0)
    x_max, y_max = np.max(head_pts, axis=0)

    box_w = max(x_max - x_min, 20.0)
    box_h = max(y_max - y_min, 20.0)

    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0

    side = max(box_w, box_h) * expand_ratio

    x1 = max(0, int(cx - side / 2.0))
    y1 = max(0, int(cy - side / 2.0))
    x2 = min(width, int(cx + side / 2.0))
    y2 = min(height, int(cy + side / 2.0))

    return x1, y1, x2, y2


def crop_head_image(
    image: Image.Image,
    head_box: Tuple[int, int, int, int],
    target_size: Tuple[int, int] = (224, 224),
) -> Image.Image:
    """
    Crops and resizes head patch for the view estimator network.
    """
    crop = image.crop(head_box)
    return crop.resize(target_size, Image.Resampling.BILINEAR)
