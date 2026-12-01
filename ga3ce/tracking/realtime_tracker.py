from typing import Optional, Tuple
import numpy as np
import mediapipe as mp


class RealTime3DPoseTracker:
    """
    High-speed 30 FPS 3D Human Pose & Skull Tracker for Webcam.
    Maps MediaPipe 3D body and head landmarks into GA3CE's standard 15-keypoint pose format:
      [0, 4, 5, 6, 7, 8, 12, 18, 19, 20, 21, 24, 26, 28, 29]
    Estimates metric 3D head position t_pose (mm) and normalized coordinates.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.mp_pose = mp.solutions.pose
        self.tracker = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        intrinsics: np.ndarray,
    ) -> Optional[dict]:
        """
        Processes a BGR webcam frame.
        Returns None if no person detected, or dict with:
          - 'head_pos_3d': (3,) metric camera position in mm [X, Y, Z]
          - 'face_forward_3d': (3,) unit 3D anatomical face orientation
          - 'normalized_pose_15': (15, 3) normalized pose keypoints
          - 'head_box': (x1, y1, x2, y2) 2D pixel bounding box
        """
        h, w, _ = frame_bgr.shape
        frame_rgb = frame_bgr[:, :, ::-1]
        results = self.tracker.process(frame_rgb)

        if not results.pose_landmarks:
            return None

        landmarks = results.pose_landmarks.landmark
        world_landmarks = (
            results.pose_world_landmarks.landmark
            if results.pose_world_landmarks
            else landmarks
        )

        # 1. Extract 2D and 3D landmarks
        pts_2d = np.array([[lm.x * w, lm.y * h] for lm in landmarks])

        # MediaPipe world coordinates: X right, Y down, Z forward (approx meters relative to hip)
        # Convert to mm
        pts_3d_world = np.array(
            [[lm.x, lm.y, lm.z] for lm in world_landmarks]
        ) * 1000.0

        # MediaPipe Head Landmarks:
        # 0: nose, 2: left eye, 5: right eye, 7: left ear, 8: right ear, 11: left shoulder, 12: right shoulder
        nose_2d = pts_2d[0]
        left_ear_2d = pts_2d[7]
        right_ear_2d = pts_2d[8]
        left_eye_2d = pts_2d[2]
        right_eye_2d = pts_2d[5]

        # 2. Estimate metric depth Z of head based on inter-ocular distance (typical human eye distance ~65 mm)
        dx = np.linalg.norm(left_eye_2d - right_eye_2d)
        fx = intrinsics[0, 0]
        cx = intrinsics[0, 2]
        cy = intrinsics[1, 2]

        if dx > 5.0:
            est_depth_mm = (fx * 65.0) / dx
        else:
            est_depth_mm = 800.0  # default 80 cm

        # Camera frame head 3D center:
        head_x = (nose_2d[0] - cx) * est_depth_mm / fx
        head_y = (nose_2d[1] - cy) * est_depth_mm / intrinsics[1, 1]
        head_pos_3d = np.array([head_x, head_y, est_depth_mm], dtype=np.float32)

        # 3. Calculate anatomical face forward vector
        # Center of skull (ears) to nose/eyes
        ear_mid_3d = (pts_3d_world[7] + pts_3d_world[8]) / 2.0
        eye_mid_3d = (pts_3d_world[2] + pts_3d_world[5]) / 2.0
        nose_3d = pts_3d_world[0]

        forward = (nose_3d + eye_mid_3d) / 2.0 - ear_mid_3d
        norm = np.linalg.norm(forward)
        if norm > 1e-4:
            face_forward_3d = forward / norm
        else:
            face_forward_3d = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        # 4. Construct 15 GA3CE keypoints in subject-normalized space
        # Pick 15 corresponding joints from MediaPipe:
        # nose(0), shoulders(11, 12), elbows(13, 14), wrists(15, 16), hips(23, 24), knees(25, 26), ankles(27, 28), ears(7, 8)
        mp_subset = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 7, 8]
        norm_pose_15 = pts_3d_world[mp_subset].copy()
        # Center at head
        norm_pose_15 -= norm_pose_15[0]
        # Scale by head size
        head_scale = 1.0 / max(np.linalg.norm(pts_3d_world[7] - pts_3d_world[8]), 50.0)
        norm_pose_15 *= head_scale

        # 5. Head bounding box in pixels [x1, y1, x2, y2]
        head_pts_2d = pts_2d[[0, 2, 5, 7, 8]]
        min_x, min_y = np.min(head_pts_2d, axis=0)
        max_x, max_y = np.max(head_pts_2d, axis=0)
        pad = max(max_x - min_x, max_y - min_y) * 0.4
        x1 = max(0, int(min_x - pad))
        y1 = max(0, int(min_y - pad * 1.2))
        x2 = min(w, int(max_x + pad))
        y2 = min(h, int(max_y + pad * 0.8))

        return {
            "head_pos_3d": head_pos_3d,
            "face_forward_3d": face_forward_3d.astype(np.float32),
            "normalized_pose_15": norm_pose_15.astype(np.float32),
            "head_box": (x1, y1, x2, y2),
        }
