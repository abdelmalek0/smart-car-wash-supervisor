from enum import Enum
from src.structs.track_state import TrackState


from enum import Enum

class Color(Enum):
    WHITE  = (230, 230, 230)
    BLACK  = (0, 0, 0)
    GREEN  = (100, 200, 100)   # softer green
    RED    = (100, 100, 220)   # softer red
    ORANGE = (80, 170, 240)    # softer orange
    BLUE = (255, 80, 80)

TrackColor = {
    TrackState.CANDIDATE: Color.BLACK,
    TrackState.DETECTED: Color.GREEN
}