from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    CONFIDENCE_THRESHOLD = .75
    # TARGET_CLASS = 3
    INSIDE_CLEANING_SECONDS = 120.0
    # MAIN_POINT     = 125
    # vertical_line  = ((600, 0), (600, MAIN_POINT))
    # vertical_line2 = ((600, MAIN_POINT), (854, 480))
    # horizontal_line = ((320, MAIN_POINT), (600, MAIN_POINT))
