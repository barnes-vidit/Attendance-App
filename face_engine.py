import cv2
import numpy as np
import mediapipe as mp
from deepface import DeepFace
from config import FACE_MODEL_NAME, DISTANCE_METRIC, RECOGNITION_THRESHOLD, LIVENESS_THRESHOLD_EYE_RATIO
from utils import logger
import math
from typing import Tuple, List, Optional, Union, Dict, Any

class LivenessDetector:
    """
    Detects liveness using facial landmarks (Eye Aspect Ratio).
    Uses MediaPipe Face Mesh.
    """
    def __init__(self) -> None:
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            min_detection_confidence=0.5, 
            min_tracking_confidence=0.5,
            refine_landmarks=True
        )
        # Landmark indices for eyes (MediaPipe topology)
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144] 
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]

    def _euclidean_dist(self, p1: Any, p2: Any) -> float:
          """Calculates Euclidean distance between two MediaPipe landmarks."""
          x1, y1 = p1.x, p1.y
          x2, y2 = p2.x, p2.y
          # Note: Coordinates are normalized [0,1]. Aspect ratio might affect 'real' distance, 
          # but for EAR ratio, relative measures usually suffice.
          return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

    def _get_ear(self, landmarks: Any, indices: List[int]) -> float:
        """
        Calculates Eye Aspect Ratio (EAR).
        EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)
        """
        # Horizontal
        p1 = landmarks[indices[0]]
        p4 = landmarks[indices[3]]
        
        # Vertical
        p2 = landmarks[indices[1]]
        p6 = landmarks[indices[5]]
        p3 = landmarks[indices[2]]
        p5 = landmarks[indices[4]]
        
        dist_h = self._euclidean_dist(p1, p4)
        dist_v1 = self._euclidean_dist(p2, p6)
        dist_v2 = self._euclidean_dist(p3, p5)
        
        if dist_h == 0: return 0.0
        return (dist_v1 + dist_v2) / (2.0 * dist_h)

    def is_alive(self, frame: np.ndarray) -> Tuple[bool, float]:
        """
        Processes a frame to detect if the user is blinking (liveness indicator).
        
        Args:
            frame (np.ndarray): BGR image frame.

        Returns:
            Tuple[bool, float]: (is_blinking, avg_ear_value)
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return False, 0.0
        
        # Check only the first face for now
        face_landmarks = results.multi_face_landmarks[0].landmark
        
        right_ear = self._get_ear(face_landmarks, self.RIGHT_EYE)
        left_ear = self._get_ear(face_landmarks, self.LEFT_EYE)
        
        avg_ear = (right_ear + left_ear) / 2.0
        
        # If EAR is below threshold, eyes are closed (blink detected)
        is_blinking = avg_ear < LIVENESS_THRESHOLD_EYE_RATIO
        return is_blinking, avg_ear


class FaceEngine:
    """
    Wrapper for DeepFace to handle face embedding extraction and matching.
    """
    def __init__(self) -> None:
        # Pre-load model to avoid lag on first frame
        try:
            logger.info(f"Initializing FaceEngine with model: {FACE_MODEL_NAME}...")
            # We perform a dummy run or variable initialization. 
            # DeepFace loads model lazily usually, but we can force it or just set backend.
            self.detector_backend = "opencv" 
            logger.info("FaceEngine ready.")
        except Exception as e:
            logger.error(f"Error initializing FaceEngine: {e}")

    def get_embedding(self, img_path_or_array: Union[str, np.ndarray]) -> Optional[List[float]]:
        """
        Extracts 128D (or other dim) face embedding vector.
        
        Args:
            img_path_or_array: Path to image or Numpy array.
            
        Returns:
            Optional[List[float]]: The embedding vector or None if failure/no face.
        """
        try:
            embedding_objs = DeepFace.represent(
                img_path=img_path_or_array,
                model_name=FACE_MODEL_NAME,
                enforce_detection=False, # We allow no face to avoid raising exceptions, but check output
                detector_backend=self.detector_backend
            )
            # DeepFace returns a list of dicts (one per face)
            if embedding_objs and len(embedding_objs) > 0:
                # Return detection confidence check if possible, or just the first face
                return embedding_objs[0]["embedding"]
            return None
        except Exception as e:
            # Common error if no face is found and enforce_detection=True
            # With False, it might return full frame embedding which is bad. 
            # Ideally, we should detect first. DeepFace.represent does detections internally.
            # logger.debug(f"DeepFace error: {e}")
            return None

    def find_match(self, current_embedding: List[float], user_db: Dict[str, Any]) -> Tuple[Optional[str], float]:
        """
        Compares current_embedding against all in user_db using Configured Metric.
        
        Args:
            current_embedding: The vector to search for.
            user_db: Dictionary of user data.
            
        Returns:
            Tuple[ID, Distance]: ID of best match (or None) and the distance value.
        """
        best_match_id: Optional[str] = None
        min_distance: float = float('inf')
        
        if not current_embedding:
            return None, 0.0

        for user_id, user_data in user_db.items():
            stored_embedding = user_data.get("embedding")
            if not stored_embedding:
                continue
            
            # Manual Distance Calculation for Speed
            # (DeepFace.verify is too slow for 1:N loop here usually, better to just compare vectors)
            u_vec = np.array(stored_embedding)
            c_vec = np.array(current_embedding)
            
            if DISTANCE_METRIC == "cosine":
                # Cosine Distance = 1 - Cosine Similarity
                numerator = np.dot(c_vec, u_vec)
                denominator = np.linalg.norm(c_vec) * np.linalg.norm(u_vec)
                
                if denominator == 0:
                    dist = 1.0
                else:
                    dist = 1.0 - (numerator / denominator)
            else:
                # Euclidean
                dist = np.linalg.norm(c_vec - u_vec)
            
            if dist < min_distance:
                min_distance = dist
                best_match_id = user_id

        if min_distance < RECOGNITION_THRESHOLD:
            return best_match_id, min_distance
        
        return None, min_distance
