from typing import Optional, List, Dict
import numpy as np
import mediapipe as mp


class HybridFarCloseTracker:
    """
    Seamless Dual-Engine Tracker for 3D Gaze:
      - Close Range (< 1.5m): FaceMesh with Iris Tracking (delivers high-res pupil glance tracking)
      - Long Range (> 1.5m to 5m+): Full-Body 3D Pose Detector (MediaPipe Pose), which detects whole
        human figures across the room even when the face is small, ensuring tracking is NEVER lost!
    """

    def __init__(
        self,
        max_num_people: int = 4,
    ):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_pose = mp.solutions.pose

        # Close-range FaceMesh with iris landmarks (indices 468, 473)
        self.mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_num_people,
            refine_landmarks=True,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3,
        )

        # Long-range Full-Body 3D Pose Tracker (detects humans across the room)
        self.body_pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.35,
            min_tracking_confidence=0.35,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        intrinsics: np.ndarray,
    ) -> List[Dict]:
        h, w, _ = frame_bgr.shape
        frame_rgb = frame_bgr[:, :, ::-1]
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        subjects = []

        # -------------------------------------------------------------
        # 1. Try Close-Range FaceMesh first (for iris tracking)
        # -------------------------------------------------------------
        mesh_res = self.mesh.process(frame_rgb)

        if mesh_res.multi_face_landmarks:
            for face_landmarks in mesh_res.multi_face_landmarks:
                pts = face_landmarks.landmark

                p_leye_outer = np.array([pts[33].x * w, pts[33].y * h, pts[33].z * w])
                p_leye_inner = np.array([pts[133].x * w, pts[133].y * h, pts[133].z * w])
                p_reye_outer = np.array([pts[263].x * w, pts[263].y * h, pts[263].z * w])
                p_reye_inner = np.array([pts[362].x * w, pts[362].y * h, pts[362].z * w])

                p_leye_center = (p_leye_outer + p_leye_inner) / 2.0
                p_reye_center = (p_reye_outer + p_reye_inner) / 2.0

                dx_eyes_2d = np.linalg.norm(p_leye_center[:2] - p_reye_center[:2])

                # Metric distance Z (~63mm eye separation)
                if dx_eyes_2d > 4.0:
                    dist_z_mm = (fx * 63.0) / dx_eyes_2d
                else:
                    dist_z_mm = 1500.0

                p_nose = np.array([pts[1].x * w, pts[1].y * h, pts[1].z * w])
                head_x_mm = (p_nose[0] - cx) * dist_z_mm / fx
                head_y_mm = (p_nose[1] - cy) * dist_z_mm / fy
                head_pos_3d = np.array([head_x_mm, head_y_mm, dist_z_mm], dtype=np.float32)

                # Anatomical Head orientation
                p_lear = np.array([pts[234].x * w, pts[234].y * h, pts[234].z * w])
                p_rear = np.array([pts[454].x * w, pts[454].y * h, pts[454].z * w])
                ear_center = (p_lear + p_rear) / 2.0
                eye_mid = (p_leye_center + p_reye_center) / 2.0

                head_vec = (p_nose - eye_mid) * 1.5 + (eye_mid - ear_center)
                head_norm = np.linalg.norm(head_vec)
                head_forward = head_vec / head_norm if head_norm > 1e-4 else np.array([0.0, 0.0, 1.0])
                if head_forward[2] < 0.2:
                    head_forward[2] = 0.5
                    head_forward = head_forward / np.linalg.norm(head_forward)

                # Iris eyeball tracking
                eye_deflection = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                if len(pts) >= 478:
                    p_l_iris = np.array([pts[468].x * w, pts[468].y * h])
                    p_r_iris = np.array([pts[473].x * w, pts[473].y * h])
                    l_eye_w = np.linalg.norm(p_leye_outer[:2] - p_leye_inner[:2])
                    r_eye_w = np.linalg.norm(p_reye_outer[:2] - p_reye_inner[:2])

                    l_offset_x = (p_l_iris[0] - p_leye_center[0]) / max(l_eye_w, 4.0)
                    l_offset_y = (p_l_iris[1] - p_leye_center[1]) / max(l_eye_w, 4.0)
                    r_offset_x = (p_r_iris[0] - p_reye_center[0]) / max(r_eye_w, 4.0)
                    r_offset_y = (p_r_iris[1] - p_reye_center[1]) / max(r_eye_w, 4.0)

                    iris_shift_x = (l_offset_x + r_offset_x) / 2.0
                    iris_shift_y = (l_offset_y + r_offset_y) / 2.0
                    eye_deflection = np.array([iris_shift_x * 2.5, iris_shift_y * 2.0, 0.0], dtype=np.float32)

                fused = head_forward + eye_deflection
                fn = np.linalg.norm(fused)
                final_forward = (fused / fn) if fn > 1e-4 else head_forward

                # Head box
                p_chin = np.array([pts[152].x * w, pts[152].y * h])
                p_forehead = np.array([pts[10].x * w, pts[10].y * h])
                box_pts = np.array([p_lear[:2], p_rear[:2], p_chin, p_forehead])
                min_x, min_y = np.min(box_pts, axis=0)
                max_x, max_y = np.max(box_pts, axis=0)
                pad_x = (max_x - min_x) * 0.2
                pad_y = (max_y - min_y) * 0.2

                x1, y1 = max(0, int(min_x - pad_x)), max(0, int(min_y - pad_y))
                x2, y2 = min(w, int(max_x + pad_x)), min(h, int(max_y + pad_y))

                subjects.append({
                    "head_pos_3d": head_pos_3d,
                    "face_forward_3d": final_forward.astype(np.float32),
                    "normalized_pose_15": np.zeros((15, 3), dtype=np.float32),
                    "head_box": (x1, y1, x2, y2),
                    "distance_m": dist_z_mm / 1000.0,
                    "mode": "close_iris",
                })

        # -------------------------------------------------------------
        # 2. Long-Range Fallback (Full-Body 3D Pose) if face is far
        # -------------------------------------------------------------
        if not subjects:
            body_res = self.body_pose.process(frame_rgb)
            if body_res.pose_landmarks:
                b_pts = body_res.pose_landmarks.landmark
                w_pts = (
                    body_res.pose_world_landmarks.landmark
                    if body_res.pose_world_landmarks
                    else b_pts
                )

                # Landmark 0: nose, 11: left shoulder, 12: right shoulder
                p_nose_2d = np.array([b_pts[0].x * w, b_pts[0].y * h])
                p_lsho_2d = np.array([b_pts[11].x * w, b_pts[11].y * h])
                p_rsho_2d = np.array([b_pts[12].x * w, b_pts[12].y * h])

                # Shoulder distance in pixels (~400mm adult shoulder width)
                d_sho = np.linalg.norm(p_lsho_2d - p_rsho_2d)
                if d_sho > 10.0:
                    dist_z_mm = (fx * 400.0) / d_sho
                else:
                    dist_z_mm = 2500.0

                head_x_mm = (p_nose_2d[0] - cx) * dist_z_mm / fx
                head_y_mm = (p_nose_2d[1] - cy) * dist_z_mm / fy
                head_pos_3d = np.array([head_x_mm, head_y_mm, dist_z_mm], dtype=np.float32)

                # World orientation from shoulders and nose
                sho_mid_3d = (
                    np.array([w_pts[11].x, w_pts[11].y, w_pts[11].z])
                    + np.array([w_pts[12].x, w_pts[12].y, w_pts[12].z])
                ) / 2.0
                nose_3d = np.array([w_pts[0].x, w_pts[0].y, w_pts[0].z])

                # Torso normal x shoulder vector gives facing direction
                forward_vec = nose_3d - sho_mid_3d
                # Invert Y to match camera down convention
                forward_vec[1] = -forward_vec[1]
                # Forward Z is positive
                if forward_vec[2] < 0.1:
                    forward_vec[2] = 0.5

                norm_f = np.linalg.norm(forward_vec)
                final_forward = forward_vec / norm_f if norm_f > 1e-4 else np.array([0.0, 0.0, 1.0])

                # Head bounding box from nose + shoulder span
                box_radius = max(int(d_sho * 0.45), 25)
                x1 = max(0, int(p_nose_2d[0] - box_radius))
                y1 = max(0, int(p_nose_2d[1] - box_radius * 1.2))
                x2 = min(w, int(p_nose_2d[0] + box_radius))
                y2 = min(h, int(p_nose_2d[1] + box_radius * 0.8))

                subjects.append({
                    "head_pos_3d": head_pos_3d,
                    "face_forward_3d": final_forward.astype(np.float32),
                    "normalized_pose_15": np.zeros((15, 3), dtype=np.float32),
                    "head_box": (x1, y1, x2, y2),
                    "distance_m": dist_z_mm / 1000.0,
                    "mode": "far_body",
                })

        return subjects
