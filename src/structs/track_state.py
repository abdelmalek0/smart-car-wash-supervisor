from enum import IntEnum


class TrackState(IntEnum):
    CANDIDATE = 0
    DETECTED = 1
    MISSED = 2
    TERMINATED = 3