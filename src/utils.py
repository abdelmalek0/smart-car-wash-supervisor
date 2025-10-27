from typing import Optional
from src.structs.colors import Color
import cv2
import numpy as np

def convert_seconds_full(seconds: float) -> str:
    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if seconds > 0 or not parts:
        parts.append(f"{seconds}s")

    return " ".join(parts)

def draw_territory_lines(frame: np.ndarray, lines: list[tuple[tuple[float, float], tuple[float, float]]], color: tuple[int, int, int] = (255, 255, 255)):
    for line in lines:
        cv2.line(frame, line[0], line[1], (255, 255, 255), 6)

def is_point_on_the_right_of_the_line(point, line):
    x1, y1 = line[0]
    x2, y2 = line[1]
    cross_product = (x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1)
    return cross_product < 0

def write_text_on_frame(frame: np.ndarray, text: str, position: tuple[float, float], font_scale: float = 1., 
                        thickness: int = 2, color: tuple[float, float, float] = (0, 0, 0), bg_color: Optional[tuple] = None):
    text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

    if bg_color:
        if bg_color == color:
            if color == Color.BLACK.value: bg_color = Color.WHITE.value
            elif color == Color.WHITE.value: bg_color = Color.BLACK.value
        cv2.rectangle(frame,
                    (position[0] - 5, position[1] - text_size[1] - 5),
                    (position[0] + text_size[0] + 5, position[1] + 5),
                    bg_color, -1)

    cv2.putText(frame, text, (position[0], position[1]),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
