import os

# Base Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
USERS_DB_PATH = os.path.join(DATA_DIR, "users.json")
ATTENDANCE_LOG_PATH = os.path.join(DATA_DIR, "attendance.csv")

# Ensure data dir exists
os.makedirs(DATA_DIR, exist_ok=True)

# Camera Settings
CAMERA_ID = 0  # Default webcam
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Face Recognition Settings
# Models: "VGG-Face", "Facenet", "Facenet512", "OpenFace", "DeepFace", "DeepID", "ArcFace", "Dlib", "SFace"
FACE_MODEL_NAME = "VGG-Face" 
# Metrics: "cosine", "euclidean", "euclidean_l2"
DISTANCE_METRIC = "cosine"
# Thresholds depend on model and metric. 
# DeepFace usually handles this, but we can enforce strictness.
RECOGNITION_THRESHOLD = 0.40  # Stricter than default for security

# Liveness / Spoof Detection
LIVENESS_THRESHOLD_EYE_RATIO = 0.25 # Aspect ratio for eye being closed
LIVENESS_CONSECUTIVE_FRAMES = 3     # Number of frames to check for action

# Attendance Logic
COOLDOWN_SECONDS = 60 # Prevent rapid spamming of logs
