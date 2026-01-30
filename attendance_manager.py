from datetime import datetime
from typing import Tuple, Dict, Optional
from storage import StorageManager
from config import COOLDOWN_SECONDS
from utils import logger

class AttendanceManager:
    """
    Manages higher-level attendance logic, including rule enforcement (debounce/cooldown).
    """
    def __init__(self) -> None:
        self.storage: StorageManager = StorageManager()
        self.last_action_time: Dict[str, datetime] = {} # user_id -> datetime

    def process_attendance(self, user_id: str) -> Tuple[bool, str, Optional[str]]:
        """
        Determines and executes the correct attendance action (IN/OUT).

        Args:
            user_id (str): The ID of the detected user.

        Returns:
            Tuple[bool, str, Optional[str]]: 
                - Success status.
                - Status message.
                - Action taken ('IN', 'OUT') or None.
        """
        # 1. Cooldown check to prevent duplicate triggers
        now = datetime.now()
        if user_id in self.last_action_time:
            elapsed = (now - self.last_action_time[user_id]).total_seconds()
            if elapsed < COOLDOWN_SECONDS:
                remaining = int(COOLDOWN_SECONDS - elapsed)
                return False, f"Cooldown active. Wait {remaining}s", None
        
        # 2. Determine Action
        users = self.storage.get_all_users()
        user_data = users.get(user_id)
        
        if not user_data:
             return False, "User not found in DB", None

        user_name = user_data.get("name", "Unknown")
        last_action = self.storage.get_last_action(user_id)
        
        # Toggle Logic: IN -> OUT -> IN
        if last_action == "IN":
            new_action = "OUT"
        else:
            new_action = "IN"
        
        # 3. Log it
        success = self.storage.log_attendance(user_id, user_name, new_action)
        
        if success:
            self.last_action_time[user_id] = now
            return True, f"Successfully Punched {new_action}", new_action
        else:
            return False, "Storage Error", None

    def get_user_name(self, user_id: str) -> str:
        """Helper to fetch username by ID."""
        users = self.storage.get_all_users()
        return users.get(user_id, {}).get("name", "Unknown")
