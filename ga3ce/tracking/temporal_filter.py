from typing import Dict, Optional
import numpy as np


class TemporalGazeFilter:
    """
    Exponential Moving Average (EMA) Temporal Filter to eliminate arrow jitter
    and provide smooth, solid 3D gaze tracking.
    """

    def __init__(self, alpha: float = 0.25):
        """
        alpha: weight for new frame (0 < alpha <= 1).
        Smaller alpha = smoother, less jitter.
        Higher alpha = more responsive to instant head flicks.
        """
        self.alpha = alpha
        self.prev_gazes: Dict[int, np.ndarray] = {}

    def filter(self, subject_id: int, current_gaze: np.ndarray) -> np.ndarray:
        current_gaze = np.asarray(current_gaze, dtype=np.float32)
        current_gaze = current_gaze / np.linalg.norm(current_gaze)

        if subject_id not in self.prev_gazes:
            self.prev_gazes[subject_id] = current_gaze
            return current_gaze

        prev = self.prev_gazes[subject_id]
        # Exponential smoothing
        smoothed = (1.0 - self.alpha) * prev + self.alpha * current_gaze
        norm = np.linalg.norm(smoothed)
        if norm > 1e-5:
            smoothed = smoothed / norm
        else:
            smoothed = current_gaze

        self.prev_gazes[subject_id] = smoothed
        return smoothed

    def reset(self):
        self.prev_gazes.clear()
