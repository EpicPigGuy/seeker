"""Update-rate bookkeeping for the vision loop.

Keeps running totals instead of a list of every interval, so memory use stays
constant no matter how long the robot runs (the old version appended to a list
forever: ~200k entries an hour at 60 Hz).
"""
import threading
import time

STUTTER_THRESHOLD = 0.3   # seconds between updates that counts as a stutter

_lock = threading.Lock()
_old_time = time.perf_counter()
position = None

_count = 0
_clean_sum = 0.0
_clean_count = 0
_positive_sum = 0.0
_positive_count = 0
_stutters = 0
last_elapsed = 0.0


def updatePositions(positions):
    """Record one update; returns seconds since the previous one."""
    global position, _old_time, _count, _clean_sum, _clean_count
    global _positive_sum, _positive_count, _stutters, last_elapsed
    now = time.perf_counter()
    with _lock:
        elapsed = now - _old_time
        _old_time = now
        position = positions
        last_elapsed = elapsed
        _count += 1
        if elapsed > 0:
            _positive_sum += elapsed
            _positive_count += 1
            if elapsed < STUTTER_THRESHOLD:
                _clean_sum += elapsed
                _clean_count += 1
        if elapsed >= STUTTER_THRESHOLD:
            _stutters += 1
    return elapsed


def summary() -> dict:
    with _lock:
        if _clean_count:
            average = _clean_sum / _clean_count
        elif _positive_count:
            average = _positive_sum / _positive_count
        else:
            average = 0.0
        return {
            "updates": _count,
            "average_interval": average,
            "updates_per_second": (1.0 / average) if average > 0 else 0.0,
            "stutters": _stutters,
        }


def printTimeSummary():
    stats = summary()
    if not stats["updates"]:
        print("No updates recorded.")
        return
    print(
        f"Average update interval (clean): {stats['average_interval']:.4f}s | "
        f"Average updates/second: {stats['updates_per_second']:.2f} | "
        f"Stutters (>={STUTTER_THRESHOLD}s): {stats['stutters']}"
    )


printTimeSumamry = printTimeSummary
