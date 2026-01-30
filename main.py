import cv2
import argparse
import time
import os
from typing import Optional
from config import CAMERA_ID, FRAME_WIDTH, FRAME_HEIGHT, LIVENESS_CONSECUTIVE_FRAMES
from utils import setup_logger, draw_text_with_background
from face_engine import FaceEngine, LivenessDetector
from storage import StorageManager
from attendance_manager import AttendanceManager

# Initialize logger
logger = setup_logger("MainCLI")

def enroll_user(name: str) -> None:
    """
    Enrollment Mode: Captures face and saves embedding via CLI.
    
    Args:
        name (str): Name of the user to register.
    """
    logger.info(f"Starting enrollment for {name}...")
    
    face_engine = FaceEngine()
    storage = StorageManager()
    
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    if not cap.isOpened():
        logger.error("Could not open webcam.")
        return

    logger.info("Press 'c' to capture face, 'q' to quit without saving.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        display_frame = frame.copy()
        
        draw_text_with_background(display_frame, f"Enroll: {name}", 20, 30, bg_color=(0, 100, 0))
        draw_text_with_background(display_frame, "Press 'c' to Capture", 20, 70)
        
        cv2.imshow("Face Enrollment", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            logger.info("Enrollment cancelled.")
            break
        elif key == ord('c'):
            logger.info("Capturing...")
            # Detect face and get embedding
            embedding = face_engine.get_embedding(frame)
            
            if embedding:
                all_users = storage.get_all_users()
                # Generating a simple ID.
                # In production, use UUID or database auto-increment.
                new_id = str(len(all_users) + 1)
                
                # Save Reference Image
                img_path = os.path.join("data", f"{new_id}_{name}.jpg")
                cv2.imwrite(img_path, frame)
                
                # Save to DB
                success = storage.save_user(new_id, name, embedding, img_path)
                
                if success:
                    logger.info(f"User {name} enrolled with ID {new_id}!")
                    break
                else:
                    logger.error("Failed to save user.")
            else:
                logger.warning("No face detected! Try again.")
    
    cap.release()
    cv2.destroyAllWindows()

def run_attendance_system() -> None:
    """Main Attendance Loop (CLI/GUI Window Version)."""
    logger.info("Starting Attendance System...")
    
    face_engine = FaceEngine()
    liveness_detector = LivenessDetector()
    storage = StorageManager()
    attendance_manager = AttendanceManager()
    
    user_db = storage.get_all_users()
    logger.info(f"Loaded {len(user_db)} users.")
    
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    blink_counter = 0
    is_live_person = False
    
    logger.info("Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        debug_frame = frame.copy()
        
        # 1. Liveness Check
        is_blinking, ear = liveness_detector.is_alive(frame)
        
        if is_blinking:
            blink_counter += 1
        else:
            if blink_counter > 0: blink_counter -= 1
            
        if blink_counter >= LIVENESS_CONSECUTIVE_FRAMES:
            is_live_person = True
            blink_counter = 0
            
        # UI for Liveness
        liveness_color = (0, 255, 0) if is_live_person else (0, 0, 255)
        live_text = "YES" if is_live_person else "NO"
        cv2.putText(debug_frame, f"Liveness: {live_text} (EAR:{ear:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, liveness_color, 2)
        
        # 2. Recognition (Only if live)
        if is_live_person:
            # Note: synchronous embedding is blocking. In heavy production, use a separate thread.
            embedding = face_engine.get_embedding(frame)
            
            if embedding:
                user_id, distance = face_engine.find_match(embedding, user_db)
                
                if user_id:
                    name = user_db[user_id]["name"]
                    
                    # 3. Mark Attendance
                    success, msg, action = attendance_manager.process_attendance(user_id)
                    
                    bg_color = (0, 100, 0) if success else (0, 0, 255)
                    display_text = f"Hello {name} ({action})" if success else f"{name}: {msg}"
                    draw_text_with_background(debug_frame, display_text, 50, 200, bg_color=bg_color)
                    
                    if success:
                         # Reset liveness to force validation for next user/attempt
                         is_live_person = False
                         time.sleep(1) # UX Pause
                else:
                    draw_text_with_background(debug_frame, "Unknown User", 50, 200, bg_color=(0, 0, 255))
        
        cv2.imshow("Attendance System", debug_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face Authentication Attendance System (CLI)")
    parser.add_argument("--mode", type=str, choices=["enroll", "start"], required=True, help="Mode: 'enroll' or 'start'")
    parser.add_argument("--name", type=str, help="Name of the user (required for enroll)")
    
    args = parser.parse_args()
    
    if args.mode == "enroll":
        if not args.name:
            print("Error: --name is required for enrollment.")
        else:
            enroll_user(args.name)
    elif args.mode == "start":
        run_attendance_system()
