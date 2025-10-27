from src.structs.track_session import TrackSession
from src.structs.track_state import TrackState


class Track:
    def __init__(self, id: int, centroid: tuple[float, float], bbox: tuple[float, float, float, float], car_state: int,
                 max_life: int, promotion_threshold: int = 10, state: TrackState = TrackState.CANDIDATE):
        self.id = id
        self.centroid = centroid
        self.bbox = bbox
        self.detected = 0
        self.missed = 0
        self.state = state
        self.car_state = car_state
        self.max_life = max_life
        self.promotion_threshold = promotion_threshold
        self.track_session = TrackSession()

    def update(self, centroid: tuple[float, float], bbox: tuple[float, float, float, float], car_state: int) -> TrackState:
        self.centroid = centroid
        self.bbox = bbox
        self.car_state = car_state
        self.detected += 1
        self.missed = 0
        self.track_session.update_time()
        if self.state == TrackState.CANDIDATE:
            if self.detected > self.promotion_threshold and self.missed < self.promotion_threshold:
                self.state = TrackState.DETECTED
            elif self.missed >= self.promotion_threshold:
                self.terminate()
        elif self.state == TrackState.MISSED:
            self.state = TrackState.DETECTED
        return self.state

    def decay_life(self) -> TrackState:
        self.missed += 1
        if self.missed >= self.max_life:
            self.terminate()
        else:
            self.state = TrackState.MISSED
        return self.state
    
    def terminate(self):
        self.state = TrackState.TERMINATED
        # self.track_session.update_time()