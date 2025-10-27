import time
from typing import Optional
from scipy.spatial.distance import euclidean as euclidean_distance

from src.config import Config
from src.structs.track import Track
from src.structs.track_state import TrackState
from src.structs.track_store import TracksStore
from src.utils import is_point_on_the_right_of_the_line
from src.structs.camera import Camera
from utils import get_camera_config

class Tracker:
    def __init__(self, camera_config: dict, max_life=30, promotion_threshold=20):
        self.next_id = 0
        self.tracks: TracksStore = TracksStore()
        self.promotion_threshold = promotion_threshold
        self.max_life = max_life
        self.notification = None
        self.notification_ts = None
        self.camera_config = camera_config

    def _get_dynamic_max_distance(self, bbox: tuple[float, float, float, float]):
        return max(bbox[2] - bbox[0], bbox[3] - bbox[1]) // 2

    def get_notification(self) -> Optional[str]:
        return self.notification
    
    def discard_notification_after(self, seconds: int = 7):
        if self.notification is not None:
            if time.time() - self.notification_ts > seconds:
                self.notification = None
                self.notification_ts = None

    def update(self, incoming_detections: list):
        self.discard_notification_after(5)
        unmatched_detections = [(tuple(c), b, car_state) for (c, b, car_state) in incoming_detections]
        # print(f'{len(unmatched_detections)=}')

        # 1) match old tracks to new detections  
        for track_id, track in self.tracks.get_not_terminated_tracks():
            best_detection_index, closest_distance = None, float("inf")

            for i, (centroid, bbox, _) in enumerate(unmatched_detections):
                distance = euclidean_distance(centroid, track.centroid)
                max_distance = self._get_dynamic_max_distance(bbox)
                if distance < closest_distance and distance < max_distance:
                    closest_distance = distance
                    best_detection_index = i

            if best_detection_index is not None:
                centroid, bbox, car_state = unmatched_detections.pop(best_detection_index)
                notification = self.tracks.update(track_id, centroid, bbox, car_state)
                if notification is not None:
                    self.notification = notification
                    self.notification_ts = time.time()
            else:
                self.tracks.decay_life(track_id)

        # 2) Remaining detections -> candidates
        for centroid, bbox, car_state in unmatched_detections:
        #     if is_point_on_the_right_of_the_line(centroid,
        #     Config.vertical_line if centroid[1] < Config.MAIN_POINT else Config.vertical_line2) or \
        #    is_point_on_the_right_of_the_line(centroid, Config.horizontal_line):
            if any(is_point_on_the_right_of_the_line(centroid, line) for line in self.camera_config['detection_area']):
                continue
                # continue
            new_track = Track(
                    id=self.next_id,
                    centroid=centroid,
                    bbox=bbox,
                    car_state=car_state,
                    max_life=self.max_life,
                    promotion_threshold=self.promotion_threshold,
                    state=TrackState.CANDIDATE,
                )
            self.tracks.add(new_track)
            self.next_id += 1
        
        return self.tracks.get_active_tracks()