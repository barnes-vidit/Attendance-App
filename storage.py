import json
import csv
import os
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional, List
from config import USERS_DB_PATH, ATTENDANCE_LOG_PATH
from utils import logger

class StorageManager:
    """
    Handles data persistence for users and attendance logs.
    """

    def __init__(self) -> None:
        self.users_db_path: str = USERS_DB_PATH
        self.attendance_path: str = ATTENDANCE_LOG_PATH
        self._initialize_storage()

    def _initialize_storage(self) -> None:
        """Creates storage files and directories if they don't exist."""
        if not os.path.exists(self.users_db_path):
            with open(self.users_db_path, 'w') as f:
                json.dump({}, f)
        
        if not os.path.exists(self.attendance_path):
            with open(self.attendance_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "UserID", "Name", "Action"])

    def save_user(self, user_id: str, name: str, embedding: Optional[List[float]] = None, image_path: Optional[str] = None) -> bool:
        """
        Registers a new user or updates an existing one.

        Args:
            user_id (str): Unique identifier for the user.
            name (str): Full name of the user.
            embedding (Optional[List[float]]): Face embedding vector.
            image_path (Optional[str]): Path to the reference image.

        Returns:
            bool: True if successful, False otherwise.
        """
        try:
            with open(self.users_db_path, 'r') as f:
                users: Dict[str, Any] = json.load(f)
            
            if user_id in users:
                logger.warning(f"User ID {user_id} exists. Overwriting data.")
            
            users[user_id] = {
                "name": name,
                "registered_at": datetime.now().isoformat(),
                "embedding": embedding,
                "image_path": image_path
            }
            
            with open(self.users_db_path, 'w') as f:
                json.dump(users, f, indent=4)
            
            logger.info(f"User {name} ({user_id}) saved successfully.")
            return True
        except Exception as e:
            logger.error(f"Error saving user to DB: {e}")
            return False

    def get_all_users(self) -> Dict[str, Any]:
        """
        Retrieves all registered users.

        Returns:
            Dict[str, Any]: Dictionary of user data keyed by user_id.
        """
        try:
            with open(self.users_db_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error reading users DB: {e}")
            return {}

    def log_attendance(self, user_id: str, name: str, action: str) -> bool:
        """
        Appends an attendance record to the CSV log.

        Args:
            user_id (str): The user's ID.
            name (str): The user's name.
            action (str): The type of action (e.g., "IN", "OUT").
        
        Returns:
            bool: True if log successful.
        """
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(self.attendance_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, user_id, name, action])
            logger.info(f"Logged {action} for {name} ({user_id}) at {timestamp}")
            return True
        except Exception as e:
            logger.error(f"Error logging attendance: {e}")
            return False

    def get_last_action(self, user_id: str) -> Optional[str]:
        """
        Retrieves the last recorded action for a specific user.

        Args:
            user_id (str): The user ID to query.

        Returns:
            Optional[str]: 'IN', 'OUT', or None if no records found.
        """
        if not os.path.exists(self.attendance_path):
            return None
        
        try:
            # We use pandas for easy tail reading, though standard CSV read is lighter. 
            # Given requirements, pandas is fine/preferred for robustness.
            df = pd.read_csv(self.attendance_path)
            if df.empty:
                return None
            
            # Filter by UserID (cast to string to ensure matching JSON keys)
            user_logs = df[df['UserID'].astype(str) == str(user_id)]
            
            if user_logs.empty:
                return None
            
            return user_logs.iloc[-1]['Action']
        except Exception as e:
            logger.error(f"Error reading attendance history: {e}")
            return None
