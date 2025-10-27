
from typing import Optional
from src.config import Config
from src.structs.track import Track
from src.structs.track_state import TrackState
from src.utils import is_point_on_the_right_of_the_line


class TracksStore:
    def __init__(self):
        self.tracks: dict[int, Track] = {}
        self.overall_confirmed_tracks = set()
        self.exterior_washed_cars = set()
    
    def add(self, track: Track):
        self.tracks[track.id] = track

    def update(self, track_id: int, centroid: tuple[float, float], bbox: tuple[float, float, float, float], car_state: int = 0) -> Optional[str]:
        previous_car_state = self.tracks[track_id].car_state
        state = self.tracks[track_id].update(centroid, bbox, car_state)
        if car_state == 2 and previous_car_state == car_state:
            self.exterior_washed_cars.add(track_id)

        if track_id not in self.overall_confirmed_tracks and state == TrackState.DETECTED:
            self.overall_confirmed_tracks.add(track_id)
        elif state == TrackState.TERMINATED:
            self.tracks.pop(track_id)
            # ic(track_id)
        elif is_point_on_the_right_of_the_line(centroid, Config.horizontal_line):
            self.tracks[track_id].terminate()
            if track_id in self.overall_confirmed_tracks: 
                return f'Car ID: {track_id} -> {self.tracks[track_id].track_session}'
            
        return None

    def decay_life(self, track_id: int):
        state = self.tracks[track_id].decay_life()
        if state == TrackState.TERMINATED:
            self.tracks.pop(track_id)

    def get_not_terminated_tracks(self):
        not_terminated_tracks = {}

        for track_id, track in self.tracks.items():
            if track.state != TrackState.TERMINATED:
                not_terminated_tracks[track_id] = track
        
        return not_terminated_tracks.items()
    
    def get_active_tracks(self):
        active_tracks = {}

        for track_id, track in self.tracks.items():
            if track.state in [TrackState.DETECTED, TrackState.CANDIDATE]:
                active_tracks[track_id] = track
        
        return active_tracks.items()
    
    def get_current_confirmed_tracks(self):
        unconfirmed_tracks = {}

        for track_id, track in self.tracks.items():
            if track.state == TrackState.DETECTED:
                unconfirmed_tracks[track_id] = track
        
        return unconfirmed_tracks.items()
    
    def get_unconfirmed_tracks(self):
        unconfirmed_tracks = {}

        for track_id, track in self.tracks.items():
            if track.state == TrackState.CANDIDATE:
                unconfirmed_tracks[track_id] = track
        
        return unconfirmed_tracks.items()