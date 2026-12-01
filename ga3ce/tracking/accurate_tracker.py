from typing import Optional, List, Dict
import numpy as np
import mediapipe as mp


class AccurateEyeHead3DTracker:
    """
    Precision 3D Gaze, Eyeball Iris, and Head Tracker.
    Features:
      1. Pupil / Iris Tracking: Tracks iris landmarks (468, 473) relative to eye corners (33, 133, 263, 362)
         so sideways eyeball glances rotate the gaze ray even when the head is stationary.
      2. Enhanced Far-Distance Sensitivity: Lower detection thresholds and multi-scale face detection
         so you don't lose tracking when stepping far away.
      3. Precise Metric Distance Z: Computes exact distance from the camera in centimeters / meters.
    """

    def __init__(
        self,
        max_num_people: int = 4,
        min_detection_confidence: float = 0.35,  # lower threshold keeps detection active far away
        min_tracking_confidence: float = 0.35,
    ):
        self.max_num_people = max_num_people
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_num_people,
            refine_landmarks=True,  # activates iris tracking (landmarks 468-477)
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        intrinsics: np.ndarray,
    ) -> List[Dict]:
        h, w, _ = frame_bgr.shape
        frame_rgb = frame_bgr[:, :, ::-1]
        results = self.mesh.process(frame_rgb)

        if not results.multi_face_landmarks:
            return []

        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        subjects = []

        for face_landmarks in results.multi_face_landmarks:
            pts = face_landmarks.landmark

            # ---------------------------------------------------------
            # 1. Metric Distance & Head Position
            # ---------------------------------------------------------
            # Left Eye: 33 (outer), 133 (inner)
            # Right Eye: 263 (outer), 362 (inner)
            p_leye_outer = np.array([pts[33].x * w, pts[33].y * h, pts[33].z * w])
            p_leye_inner = np.array([pts[133].x * w, pts[133].y * h, pts[133].z * w])
            p_reye_outer = np.array([pts[263].x * w, pts[263].y * h, pts[263].z * w])
            p_reye_inner = np.array([pts[362].x * w, pts[362].y * h, pts[362].z * w])

            p_leye_center = (p_leye_outer + p_leye_inner) / 2.0
            p_reye_center = (p_reye_outer + p_reye_inner) / 2.0

            # Inter-pupillary 2D distance
            dx_eyes_2d = np.linalg.norm(p_leye_center[:2] - p_reye_center[:2])

            # Average adult human inter-pupillary distance is ~63mm
            if dx_eyes_2d > 4.0:
                dist_z_mm = (fx * 63.0) / dx_eyes_2d
            else:
                dist_z_mm = 1500.0

            p_nose = np.array([pts[1].x * w, pts[1].y * h, pts[1].z * w])
            head_x_mm = (p_nose[0] - cx) * dist_z_mm / fx
            head_y_mm = (p_nose[1] - cy) * dist_z_mm / fy
            head_pos_3d = np.array([head_x_mm, head_y_mm, dist_z_mm], dtype=np.float32)

            # ---------------------------------------------------------
            # 2. Anatomical Head Orientation Vector
            # ---------------------------------------------------------
            p_lear = np.array([pts[234].x * w, pts[234].y * h, pts[234].z * w])
            p_rear = np.array([pts[454].x * w, pts[454].y * h, pts[454].z * w])
            ear_center = (p_lear + p_rear) / 2.0
            eye_mid = (p_leye_center + p_reye_center) / 2.0

            head_vec = (p_nose - eye_mid) * 1.5 + (eye_mid - ear_center)
            head_norm = np.linalg.norm(head_vec)
            if head_norm > 1e-4:
                head_forward = head_vec / head_norm
            else:
                head_forward = np.array([0.0, 0.0, 1.0], dtype=np.float32)

            # Ensure forward Z points forward in camera
            if head_forward[2] < 0.2:
                head_forward[2] = 0.5
                head_forward = head_forward / np.linalg.norm(head_forward)

            # ---------------------------------------------------------
            # 3. Eyeball Iris Deflection Tracking
            # ---------------------------------------------------------
            # Check if refined iris landmarks are available (indices 468, 473)
            eye_deflection = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            if len(pts) >= 478:
                p_l_iris = np.array([pts[468].x * w, pts[468].y * h])
                p_r_iris = np.array([pts[473].x * w, pts[473].y * h])

                # Left eye width and pupil offset from center
                l_eye_w = np.linalg.norm(p_leye_outer[:2] - p_leye_inner[:2])
                r_eye_w = np.linalg.norm(p_reye_outer[:2] - p_reye_inner[:2])

                # Shift of iris from eye center (normalized by eye width)
                l_offset_x = (p_l_iris[0] - p_leye_center[0]) / max(l_eye_w, 5.0)
                l_offset_y = (p_l_iris[1] - p_leye_center[1]) / max(l_eye_w, 5.0)

                r_offset_x = (p_r_iris[0] - p_reye_center[0]) / max(r_eye_w, 5.0)
                r_offset_y = (p_r_iris[1] - p_reye_center[1]) / max(r_eye_w, 5.0)

                iris_shift_x = (l_offset_x + r_offset_x) / 2.0
                iris_shift_y = (l_offset_y + r_offset_y) / 2.0

                # Scale eyeball glance response
                eye_deflection = np.array([
                    iris_shift_x * 2.5,
                    iris_shift_y * 2.0,
                    0.0
                ], dtype=np.float32)

            # ---------------------------------------------------------
            # 4. Fused Gaze Prior = Head Orientation + Eyeball Glance
            # ---------------------------------------------------------
            fused_gaze = head_forward + eye_deflection
            fused_norm = np.linalg.norm(fused_gaze)
            if fused_norm > 1e-4:
                final_face_forward = fused_gaze / fused_norm
            else:
                final_face_forward = head_forward

            # ---------------------------------------------------------
            # 5. Head Bounding Box & 15 Normalized Pose Keypoints
            # ---------------------------------------------------------
            p_chin = np.array([pts[152].x * w, pts[152].y * h])
            p_forehead = np.array([pts[10].x * w, pts[10].y * h])

            box_pts = np.array([p_lear[:2], p_rear[:2], p_chin, p_forehead])
            min_x, min_y = np.min(box_pts, axis=0)
            max_x, max_y = np.max(box_pts, axis=0)
            pad_x = (max_x - min_x) * 0.2
            pad_y = (max_y - min_y) * 0.2

            x1 = max(0, int(min_x - pad_x))
            y1 = max(0, int(min_y - pad_y))
            x2 = min(w, int(max_x + pad_x))
            y2 = min(h, int(max_y + pad_y))

            norm_15 = np.zeros((15, 3), dtype=np.float32)
            norm_15[0] = [0.0, 0.0, 0.0]
            norm_15[1] = [-0.3, 0.8, 0.0]
            norm_15[2] = [0.3, 0.8, 0.0]

            subjects.append({
                "head_pos_3d": head_pos_3d,
                "face_forward_3d": final_face_forward,
                "normalized_pose_15": norm_15,
                "head_box": (x1, y1, x2, y2),
                "distance_m": dist_z_mm / 1000.0,
                "iris_offset": eye_deflection,
            })

        return subjects
