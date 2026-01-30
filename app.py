from flask import Flask, render_template, Response, request, redirect, url_for
import cv2
import threading
import os
from typing import Generator, Any
from config import CAMERA_ID, FRAME_WIDTH, FRAME_HEIGHT, LIVENESS_CONSECUTIVE_FRAMES
from face_engine import FaceEngine, LivenessDetector
from storage import StorageManager
from attendance_manager import AttendanceManager
from utils import logger, draw_text_with_background

app = Flask(__name__)

# -- Global Service Instances --
# Initialized at module level for persistence across requests
face_engine = FaceEngine()
liveness_detector = LivenessDetector()
storage = StorageManager()
attendance_manager = AttendanceManager()

# -- Global State --
# In a real production app (Gunicorn/uWSGI), globals are process-bound. 
# For a single-process demo, this is acceptable. 
# For multi-process, use Redis/Database for state.
class AppState:
    blink_counter: int = 0
    is_live_person: bool = False

app_state = AppState()
camera_lock = threading.Lock()

# Initialize Camera
cap = cv2.VideoCapture(CAMERA_ID)
if cap.isOpened():
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
else:
    logger.error("Webcam not accessible! Check connection.")

def generate_frames(is_enroll_mode: bool = False) -> Generator[bytes, None, None]:
    """
    Video streaming generator function.
    
    Args:
        is_enroll_mode (bool): If True, bypasses attendance logic.
    
    Yields:
        bytes: MJPEG encoding frame.
    """
    while True:
        with camera_lock:
            success, frame = cap.read()
        
        if not success:
            break
            
        frame = cv2.flip(frame, 1)
        
        if not is_enroll_mode:
            _process_attendance_frame(frame)
        
        # Encode for web streaming
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
            
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

def _process_attendance_frame(frame: Any) -> None:
    """Helper to process a frame for attendance (Liveness + Recognition)."""
    # 1. Liveness
    is_blinking, _ = liveness_detector.is_alive(frame)
    
    if is_blinking:
        app_state.blink_counter += 1
    else:
        if app_state.blink_counter > 0: 
            app_state.blink_counter -= 1
    
    if app_state.blink_counter >= LIVENESS_CONSECUTIVE_FRAMES:
        app_state.is_live_person = True
        app_state.blink_counter = 0
    
    # UI Text
    color = (0, 255, 0) if app_state.is_live_person else (0, 0, 255)
    cv2.putText(frame, f"Liveness: {'YES' if app_state.is_live_person else 'NO'}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    # 2. Recognition
    if app_state.is_live_person:
        embedding = face_engine.get_embedding(frame)
        
        if embedding:
            user_db = storage.get_all_users()
            user_id, distance = face_engine.find_match(embedding, user_db)
            
            if user_id:
                name = user_db[user_id]["name"]
                success, msg, action = attendance_manager.process_attendance(user_id)
                
                # Feedback text
                display_text = f"{name}: {action}" if success else f"{name}: Logged"
                bg_color = (0, 100, 0) if success else (0, 100, 100)
                
                draw_text_with_background(frame, display_text, 50, 200, bg_color=bg_color)
                
                if success:
                    app_state.is_live_person = False # Reset
            else:
                 draw_text_with_background(frame, "Unknown User", 50, 200, bg_color=(0, 0, 255))

@app.route('/')
def index() -> str:
    return render_template('index.html')

@app.route('/enroll_page')
def enroll_page() -> str:
    return render_template('enroll.html')

@app.route('/video_feed')
def video_feed() -> Response:
    return Response(generate_frames(is_enroll_mode=False), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/enroll_feed')
def enroll_feed() -> Response:
    return Response(generate_frames(is_enroll_mode=True), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/data')
def view_data() -> str:
    import pandas as pd
    from flask import render_template_string
    
    table_html = "<p class='text-muted'>No logs available.</p>"
    if os.path.exists(storage.attendance_path):
        try:
            df = pd.read_csv(storage.attendance_path)
            if not df.empty:
                df = df.iloc[::-1] # Reverse order
                table_html = df.to_html(classes="table table-striped table-hover", index=False)
        except Exception as e:
            logger.error(f"Error reading logs: {e}")

    # For a real app, this should be a Jinja template
    template = """
    {% extends "layout.html" %}
    {% block content %}
    <h3 class="mb-3">Attendance Logs</h3>
    <div class="card shadow-sm">
        <div class="card-body p-0">
            <div class="table-responsive">
                {{ table_html|safe }}
            </div>
        </div>
    </div>
    {% endblock %}
    """
    return render_template_string(template, table_html=table_html)

@app.route('/register_user', methods=['POST'])
def register_user() -> Any:
    name = request.form.get('name')
    if not name:
        return redirect(url_for('enroll_page', message="Name is required"))
    
    with camera_lock:
        ret, frame = cap.read()
    
    if ret:
        frame = cv2.flip(frame, 1)
        embedding = face_engine.get_embedding(frame)
        
        if embedding:
            all_users = storage.get_all_users()
            new_id = str(len(all_users) + 1)
            
            img_path = os.path.join("data", f"{new_id}_{name}.jpg")
            cv2.imwrite(img_path, frame)
            
            success = storage.save_user(new_id, name, embedding, img_path)
            if success:
                return render_template('enroll.html', message=f"Successfully Enrolled {name}!")
            else:
                return render_template('enroll.html', message="Database Error.")
        else:
             return render_template('enroll.html', message="No face detected. Please try again.")
    
    return render_template('enroll.html', message="Camera functionality error.")

if __name__ == '__main__':
    # Threaded needed for streaming
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
