import cv2
import logging
import sys
import numpy as np
from typing import Tuple, Optional

# Setup Logging
def setup_logger(name: str = "AttendanceApp") -> logging.Logger:
    """
    Configures and returns a logger instance with standard formatting.
    
    Args:
        name (str): The name of the logger.

    Returns:
        logging.Logger: Configured logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Prevent adding multiple handlers if function is called multiple times
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger

logger = setup_logger()

def resize_frame(frame: np.ndarray, width: int = 640) -> Optional[np.ndarray]:
    """
    Resizes an image frame to a specific width while maintaining aspect ratio.
    
    Args:
        frame (np.ndarray): The input image frame.
        width (int): Target width.

    Returns:
        Optional[np.ndarray]: Resized frame or None if input is empty.
    """
    if frame is None:
        return None
    (h, w) = frame.shape[:2]
    r = width / float(w)
    dim = (width, int(h * r))
    return cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)

def draw_text_with_background(
    img: np.ndarray, 
    text: str, 
    x: int, 
    y: int, 
    font_scale: float = 0.6, 
    thickness: int = 1, 
    text_color: Tuple[int, int, int] = (255, 255, 255), 
    bg_color: Tuple[int, int, int] = (0, 0, 0)
) -> None:
    """
    Draws text with a filled rectangular background for better visibility.
    
    Args:
        img (np.ndarray): The target image to draw on.
        text (str): The text string to display.
        x (int): X-coordinate of the text origin.
        y (int): Y-coordinate of the text origin.
        font_scale (float): Scale of the font.
        thickness (int): Thickness of the font strokes.
        text_color (Tuple[int, int, int]): BGR color for the text.
        bg_color (Tuple[int, int, int]): BGR color for the background box.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Background rectangle
    cv2.rectangle(img, (x, y - text_height - 5), (x + text_width, y + 5), bg_color, -1)
    # Text
    cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness)
