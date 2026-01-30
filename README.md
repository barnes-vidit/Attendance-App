# Face Authentication Attendance System

A production-style, local Face Authentication System built with Python, DeepFace, and MediaPipe. 
This system performs real-time face identification, liveness detection, and attendance logging (Punch In/Out).

## Features

*   **Real-Time Webcam Input**: Captures video stream from the local system camera (`cv2.VideoCapture`).
*   **Lighting Robustness**: Uses **Cosine Similarity** metric which is less sensitive to magnitude (brightness) changes than Euclidean distance.
*   **Spoof Prevention**: Implements a **Liveness Check** (Eye-Blink Detection) using MediaPipe to reject static photo attacks.
*   **Face Identification**: One-Shot learning using **DeepFace** (VGG-Face) embeddings.
*   **Attendance Actions**: Automatically handles "Punch In" and "Punch Out" with cooldown logic.

## Prerequisites

*   Python 3.8+
*   Webcam

### Installation

1.  Clone logic:
    ```bash
    git clone <repo>
    cd attendance_app
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Enrollment (Register a User)
Run the enrollment mode to capture your face and generate an embedding.
```bash
python main.py --mode enroll --name "JohnDoe"
```
*   **Instructions**: Look at the camera. Press **'c'** to capture. Press **'q'** to cancel.
*   The system saves a reference image and the embedding in `data/users.json`.

### 3. Web UI (Recommended)
Run the Flask web server for a graphical interface.
```bash
python app.py
```
*   Open your browser to `http://localhost:5000`.
*   **Dashboard**: Shows the live feed and attendance status.
*   **Enroll User**: Click "Enroll User" in the sidebar to register a new face interactively.
*   **View Logs**: See the tabular history of attendance.

### 4. CLI Usage (Legacy)
#### Enrollment
```bash
python main.py --mode enroll --name "JohnDoe"
```

#### Attendance Loop
```bash
python main.py --mode start
```

## System Architecture & Design

### 1. Model & Approach
*   **Face Recognition**: The system uses **DeepFace** with the **VGG-Face** backbone.
    *   *Why*: VGG-Face provides a robust 4096-D (or 2622-D depending on implementation layer) feature vector that is highly effective for "One-Shot Learning" (recognizing a person from a single enrollment photo).
*   **Metric**: We use **Cosine Similarity** with a strict threshold (`0.40`).
    *   *Logic*: Face embeddings are vectors in a hyperspace. Cosine similarity measures the angle between them, which is robust to lighting magnitude changes compared to Euclidean distance.
*   **Liveness Detection**: **MediaPipe Face Mesh**.
    *   *Algorithm*: We calculate the Eye Aspect Ratio (EAR) to detect voluntary blinks. This prevents simple presentation attacks (holding up a static printed photo).

### 2. Training Process
*   **Pre-trained Model**: This system utilizes **Transfer Learning** principles. We do **NOT** train a model from scratch.
*   **Weights**: The VGG-Face model was pre-trained on a massive dataset (Millions of faces) to learn facial features.
*   **Enrollment**: When you "register" a user, we simply perform a **Forward Pass** to extract their feature vector (embedding) and store it. No backpropagation or weight updates occur.

### 3. Accuracy & Expectations
*   **Ideal Conditions**: >95% accuracy in well-lit, frontal face scenarios.
*   **Real-World**: ~85-90% accuracy.
*   **Factors**:
    *   **Lighting**: Uneven lighting causes shadows that change the vector significantly.
    *   **Pose**: Side profiles (>30 degrees yaw) are hard to match against a frontal enrollment photo.
    *   **Aging/Accessories**: Glasses or beard changes can lower similarity scores.

### 4. Known Failure Cases
*   **Spoofing**: High-quality video replays (on 4K screens) or 3D masks can bypass the blink detector.
*   **Twins/Lookalikes**: Deep learning models can sometimes conflate siblings with very similar facial stuctures.
*   **Occlusion**: Heavy bangs or masks covering the face will prevent detection.

### 5. Implementation Trade-offs
*   **DeepFace (Heavy) vs OpenCV (Light)**:
    *   *Decision*: We chose DeepFace (TensorFlow backend) for **Accuracy**.
    *   *Trade-off*: The app consumes ~1GB RAM and has a slower startup time (5-10s) compared to a lightweight Haar Cascade approach, but the recognition is production-grade.
*   **Local Storage (JSON/CSV) vs SQL**:
    *   *Decision*: JSON/CSV for **Simplicity** and portability.
    *   *Trade-off*: Not thread-safe for high concurrency and O(N) lookup speed is slow for >1000 users. For larger scale, a Vector DB (Milvus/Faiss) is required.

## Troubleshooting
*   **"No compatible GPU found"**: The system runs fine on CPU (default for standard DeepFace utilization).
*   **"Model download failed"**: DeepFace downloads weights on first run (~500MB). Ensure internet connection is active for the first execution. 

## License
MIT
