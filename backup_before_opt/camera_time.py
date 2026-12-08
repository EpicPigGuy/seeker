import time

old_time = time.perf_counter()
position = None
update_times = []

def updatePositions(positions):
    global position, old_time
    now = time.perf_counter()
    elapsed = now - old_time
    position = positions
    update_times.append(elapsed)
    old_time = now
    return elapsed

def printTimeSummary():
    if not update_times:
        print("No updates recorded.")
        return
        
    stutter_threshold = 0.3
    clean_times = [t for t in update_times if 0 < t < stutter_threshold]
    
    if not clean_times:
        clean_times = [t for t in update_times if t > 0]
        
    average_interval = sum(clean_times) / len(clean_times) if clean_times else 0.0
    updates_per_second = 1.0 / average_interval if average_interval > 0 else 0.0
    
    stutters = sum(t >= stutter_threshold for t in update_times)
    
    print(
        f"Average update interval (clean): {average_interval:.4f}s | "
        f"Average updates/second: {updates_per_second:.2f} | "
        f"Stutters (>={stutter_threshold}s): {stutters}"
    )

printTimeSumamry = printTimeSummary
