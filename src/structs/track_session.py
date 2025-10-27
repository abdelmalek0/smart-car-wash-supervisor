from datetime import datetime

from src.utils import convert_seconds_full


class TrackSession:
    def __init__(self):
        self._entrance_time = datetime.now()
        self._exit_time = datetime.now()

    def update_time(self):
        self._exit_time = datetime.now()

    def duration(self):
        end_time = self._exit_time or datetime.now()
        return (end_time - self._entrance_time).total_seconds()

    def __repr__(self):
        return f"Duration: {convert_seconds_full(self.duration())}"
