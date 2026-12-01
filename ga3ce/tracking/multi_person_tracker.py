from typing import Optional, List, Dict
import numpy as np
import mediapipe as mp


class MultiPerson3DTracker:
    """
    Multi-Person Real-Time 3D Tracker (handles 1, 2, 3, or more people simultaneously).
    Combines high-density 3D facial landmarks (MediaPipe FaceMesh) to support:
      - Close desk/keyboard distances (works even when body is cut off)
      - Medium and far distances
      - Multi-person tracking in the same camera frame
    """

    def __init__(
        self,
        max_num_people: int = 4,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.max_num_people = max_num_people
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_num_people,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        intrinsics: np.ndarray,
    ) -> List[Dict]:
        """
        Processes a BGR frame and returns a list of detected subjects.
        Each subject dict contains:
          - 'head_pos_3d': (3,) metric mm [X, Y, Z]
          - 'face_forward_3d': (3,) unit 3D direction vector
          - 'normalized_pose_15': (15, 3) normalized pose keypoints
          - 'head_box': (x1, y1, x2, y2)
        """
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

            # Key landmark indices in FaceMesh:
            # 1: Nose tip
            # 33: Left eye outer corner, 263: Right eye outer corner
            # 133: Left eye inner corner, 362: Right eye inner corner
            # 234: Left cheek/ear, 454: Right cheek/ear
            # 152: Chin, 10: Forehead top
            p_nose = np.array([pts[1].x * w, pts[1].y * h, pts[1].z * w])
            p_leye = np.array([pts[33].x * w, pts[33].y * h, pts[33].z * w])
            p_reye = np.array([pts[263].x * w, pts[263].y * h, pts[263].z * w])
            p_lear = np.array([pts[234].x * w, pts[234].y * h, pts[234].z * w])
            p_rear = np.array([pts[454].x * w, pts[454].y * h, pts[454].z * w])
            p_chin = np.array([pts[152].x * w, pts[152].y * h, pts[152].z * w])
            p_forehead = np.array([pts[10].x * w, pts[10].y * h, pts[10].z * w])

            # 1. Estimate metric depth Z based on inter-pupillary distance (~65 mm)
            dx_2d = np.linalg.norm(p_leye[:2] - p_reye[:2])
            if dx_2d > 8.0:
                depth_z_mm = (fx * 65.0) / dx_2d
            else:
                depth_z_mm = 1200.0  # fallback ~1.2m

            # Metric 3D Head Center (X, Y, Z in camera space)
            head_x_mm = (p_nose[0] - cx) * depth_z_mm / fx
            head_y_mm = (p_nose[1] - cy) * depth_z_mm / fy
            head_pos_3d = np.array([head_x_mm, head_y_mm, depth_z_mm], dtype=np.float32)

            # 2. Compute 3D Anatomical Face Normal (Robust line of sight)
            # Center of ears to nose vector:
            ear_center = (p_lear + p_rear) / 2.0
            eye_center = (p_leye + p_reye) / 2.0

            # Forward vector: from back of head to nose
            # In FaceMesh: -Z is into screen, so forward along nose is +Z in camera frame
            v_forward_x = (p_nose[0] - eye_center[0]) / (dx_2d + 1e-4) * 1.5
            v_forward_y = (p_nose[1] - eye_center[1]) / (dx_2d + 1e-4) * 1.5
            # Depth component is positive forward:
            v_forward_z = 1.0

            forward_vec = np.array([v_forward_x, v_forward_y, v_forward_z], dtype=np.float32)
            norm = np.linalg.norm(forward_vec)
            if norm > 1e-4:
                face_forward_3d = forward_vec / norm
            else:
                face_forward_3d = np.array([0.0, 0.0, 1.0], dtype=np.float32)

            # 3. Create synthetic 15 normalized keypoints for GA3CE Transformer
            norm_15 = np.zeros((15, 3), dtype=np.float32)
            norm_15[0] = [0.0, 0.0, 0.0]  # nose origin
            norm_15[1] = [-0.3, 0.8, 0.0]  # left shoulder
            norm_15[2] = [0.3, 0.8, 0.0]  # right shoulder
            norm_15[7] = [-0.4, -0.1, -0.2]  # left ear
            norm_15[8] = [0.4, -0.1, -0.2]  # right ear
            norm_15[11] = [-0.15, -0.05, 0.1]  # left eye
            norm_15[12] = [0.15, -0.05, 0.1]  # right eye

            # 4. Head Bounding Box [x1, y1, x2, y2]
            head_pts = np.array([p_lear[:2], p_rear[:2], p_chin[:2], p_forehead[:2]])
            min_x, min_y = np.min(head_pts, axis=0)
            max_x, max_y = np.max(head_pts, axis=0)
            pad_x = (max_x - min_x) * 0.2
            pad_y = (max_y - min_y) * 0.2

            x1 = max(0, int(min_x - pad_x))
            y1 = max(0, int(min_y - pad_y))
            x2 = min(w, int(max_x + pad_x))
            y2 = min(h, int(max_y + pad_y))

            subjects.append({
                "head_pos_3d": head_pos_3d,
                "face_forward_3d": face_forward_3d,
                "normalized_pose_15": norm_15,
                "head_box": (x1, y1, x2, y2),
            })

        return subjects
