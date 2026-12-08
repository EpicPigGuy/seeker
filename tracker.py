"""Gives each detection a track number that stays the same from frame to frame, so the
robot can follow "that one object" instead of re-picking from the list every loop.

Simple and cheap on purpose: a detection continues the track of the same class whose
last box overlaps it most (or, for a fast-moving object, whose center is close enough).
A track that hasn't been seen for MAX_AGE_S is forgotten. Track numbers start at 1 and
only go up (until the program restarts).
"""
from __future__ import annotations

import itertools
import threading

MAX_AGE_S = 0.5          # forget a track not seen for this long
MIN_IOU = 0.1            # boxes overlapping at least this much can be the same object
MAX_CENTER_JUMP = 0.75   # ...or whose centers moved less than this many box sizes


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _center_jump(a, b) -> float:
    """Distance between box centers, in units of the bigger box's larger side."""
    dx = (a[0] + a[2] - b[0] - b[2]) / 2.0
    dy = (a[1] + a[3] - b[1] - b[3]) / 2.0
    size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1.0)
    return (dx * dx + dy * dy) ** 0.5 / size


class Tracker:
    def __init__(self, max_age: float = MAX_AGE_S):
        self._max_age = max_age
        self._tracks: dict[int, tuple[int, tuple, float]] = {}   # id -> (class_id, box, last_seen)
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def update(self, detections, now: float) -> list[int]:
        """detections: list of (class_id, (x1, y1, x2, y2)). Returns one track id per detection.
        Call with frames in time order."""
        with self._lock:
            self._tracks = {tid: t for tid, t in self._tracks.items() if now - t[2] <= self._max_age}

            # Every plausible (detection, track) pair, best first; then match greedily.
            pairs = []
            for di, (class_id, box) in enumerate(detections):
                for tid, (track_class, track_box, _) in self._tracks.items():
                    if track_class != class_id:
                        continue
                    iou = _iou(box, track_box)
                    jump = _center_jump(box, track_box)
                    if iou >= MIN_IOU or jump <= MAX_CENTER_JUMP:
                        pairs.append((-iou, jump, di, tid))
            pairs.sort()

            ids = [0] * len(detections)
            used_tracks = set()
            for _, _, di, tid in pairs:
                if ids[di] or tid in used_tracks:
                    continue
                ids[di] = tid
                used_tracks.add(tid)

            for di, (class_id, box) in enumerate(detections):
                if not ids[di]:
                    ids[di] = next(self._ids)
                self._tracks[ids[di]] = (class_id, tuple(float(v) for v in box), now)
            return ids
