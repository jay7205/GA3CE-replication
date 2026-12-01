from typing import Tuple, Optional, List
import numpy as np
import cv2


def project_3d_to_2d(
    point_3d: np.ndarray,
    intrinsics: np.ndarray,
) -> Optional[Tuple[int, int]]:
    """
    Projects a 3D point (X, Y, Z) in camera space to 2D pixel coordinates (u, v).
    intrinsics: 3x3 pinhole camera intrinsic matrix K.
    Returns: (u, v) integer pixel coordinates, or None if the point is behind the camera.
    """
    X, Y, Z = point_3d
    if Z <= 1e-3:
        return None

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    u = int(round((fx * X) / Z + cx))
    v = int(round((fy * Y) / Z + cy))

    return u, v


def draw_3d_gaze_ray(
    image: np.ndarray,
    head_pos_3d: np.ndarray,
    gaze_dir_3d: np.ndarray,
    intrinsics: np.ndarray,
    ray_length_mm: float = 800.0,
    color: Tuple[int, int, int] = (0, 255, 0),  # BGR Green
    thickness: int = 3,
    tip_length: float = 0.2,
) -> np.ndarray:
    """
    Renders a 3D gaze ray starting at head_pos_3d and pointing along gaze_dir_3d.
    """
    # 1. Start point is head position
    pt_start_3d = head_pos_3d
    # 2. End point extends along the 3D unit gaze direction
    pt_end_3d = head_pos_3d + gaze_dir_3d * ray_length_mm

    # 3. Project both 3D points to 2D pixel coordinates
    start_2d = project_3d_to_2d(pt_start_3d, intrinsics)
    end_2d = project_3d_to_2d(pt_end_3d, intrinsics)

    if start_2d is None or end_2d is None:
        return image

    # 4. Draw start origin circle
    cv2.circle(image, start_2d, 6, (0, 0, 255), -1)  # Red dot at face origin

    # 5. Draw prominent directional 3D arrow
    cv2.arrowedLine(
        image,
        start_2d,
        end_2d,
        color,
        thickness,
        tipLength=tip_length,
    )

    return image


def draw_gaze_overlay(
    image: np.ndarray,
    subject_idx: int,
    head_box: Tuple[int, int, int, int],
    head_pos_3d: np.ndarray,
    gaze_dir_3d: np.ndarray,
    intrinsics: np.ndarray,
    distance_m: Optional[float] = None,
    color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """
    Draws head bounding box, distance badge, and prominent 3D gaze pointer.
    """
    x1, y1, x2, y2 = head_box

    # 1. Draw head box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    # 2. Draw 3D gaze ray
    pos_mm = head_pos_3d.copy()
    if pos_mm[2] < 20.0:
        pos_mm = pos_mm * 1000.0

    image = draw_3d_gaze_ray(
        image,
        head_pos_3d=pos_mm,
        gaze_dir_3d=gaze_dir_3d,
        intrinsics=intrinsics,
        ray_length_mm=850.0,
        color=color,
        thickness=4,
    )

    # 3. Label text with EXACT DISTANCE beside the person
    dist_str = f"{distance_m:.2f}m" if distance_m is not None else f"{pos_mm[2]/1000.0:.2f}m"
    badge_text = f"P{subject_idx} | Dist: {dist_str}"
    
    # Text background badge for clarity
    (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    badge_y1 = max(0, y1 - th - 12)
    cv2.rectangle(image, (x1, badge_y1), (x1 + tw + 10, y1), (20, 20, 20), -1)
    cv2.rectangle(image, (x1, badge_y1), (x1 + tw + 10, y1), color, 1)
    
    cv2.putText(
        image,
        badge_text,
        (x1 + 5, y1 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return image
