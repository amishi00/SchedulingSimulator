EPS = 1e-6

def rank_fn(age):
    """Given an age, return the corresponding rank based on the defined rank_data."""
    current_rank = rank_data[0][1]
    for a, r in rank_data:
        if age >= a - EPS:
            current_rank = r
        else:
            break
    return current_rank

def rank_inverse(current_age, target_rank, rank_function):
    """Given a current age and a target rank, compute the exact age threshold where the job would hit that rank."""
    if rank_function(current_age) >= target_rank:
        return current_age
    for a, r in rank_data:
        if a > current_age + EPS:
            if r >= target_rank:
                return a
    return float('inf')


def time_to_rank(jobs,rank):
    dt = 0
    for j in jobs:
        target_age = rank_inverse(j.age,rank,rank_fn)
        dt += target_age - j.age
    return dt
# 
# Monotonically increasing rank (larger number = worse priority)
rank_data = [
    (0.0, 1),           # Age 0.0 to 2.0 -> Rank 1
    (2.0, 2),           # Age 2.0 to 5.0 -> Rank 2
    (5.0, 3),           # Age 5.0 to 10.0 -> Rank 3
    (10.0, 4),          # Age 10.0 to inf -> Rank 4
    (float('inf'), 5)
]


import job_queue
from snapshot_visualizer import SnapshotVisualizer

jobs = [
    job_queue.Job(id=1, arrival_time=0.0, size=5.0,  age=0.5,  remaining=5.0,  start=None, end=None),  # rank 1
    job_queue.Job(id=2, arrival_time=0.0, size=8.0,  age=1.5,  remaining=8.0,  start=None, end=None),  # rank 1
    job_queue.Job(id=3, arrival_time=0.0, size=3.0,  age=3.0,  remaining=3.0,  start=None, end=None),  # rank 2
    job_queue.Job(id=4, arrival_time=0.0, size=6.0,  age=7.0,  remaining=6.0,  start=None, end=None),  # rank 3
    job_queue.Job(id=5, arrival_time=0.0, size=10.0, age=12.0, remaining=10.0, start=None, end=None),  # rank 4
]

peaks = [(i, rank_data[i][1]) for i in range(1,len(rank_data)-1) if rank_data[i][1] > rank_data[i-1][1] and rank_data[i][1] > rank_data[i+1][1]]
valleys = [(i, rank_data[i][1]) for i in range(1,len(rank_data)-1) if rank_data[i][1] < rank_data[i-1][1] and rank_data[i][1] < rank_data[i+1][1]]

def time_to_next_peak(job):
    for a,r in peaks:
        if a > job.age + EPS:
            return time_to_rank(jobs, r)
    return float('inf')


def time_to_next_valley(j):
    for a, r in valleys:
        if a > j.age + EPS:
            return time_to_rank(jobs, r)
    return float('inf')


def simulate_events(jobs):
    """
    At each event, advance running (lowest-rank) jobs and print a list of
    (age, rank) for every job.  Stops when all jobs share the same rank.

    Events (whichever comes first):
      1. Running jobs reach the next lowest (waiting) rank.
      2. A running job crosses a peak in rank_data.
      3. A running job crosses a valley in rank_data.
    """
    snapshot_list = []
    while True:
        # --- who is running vs waiting ---
        lowest = min(rank_fn(j.age) for j in jobs)
        R       = [j for j in jobs if rank_fn(j.age) == lowest]
        waiting = [j for j in jobs if rank_fn(j.age) > lowest]

        # termination: all jobs have the same rank
        if not waiting:
            break

        n = len(R)

        # Event 1: running jobs reach the next lowest rank
        target_rank = min(rank_fn(w.age) for w in waiting)
        dt1 = time_to_rank(R, target_rank)

        # Event 2: earliest peak any running job will cross
        dt2 = float('inf')
        for j in jobs:
            dt = time_to_next_peak(j)
            dt2 = min(dt2,dt)

        # Event 3: earliest valley any running job will cross
        dt3 = float('inf')
        for j in jobs:
            dt = time_to_next_valley(j)
            dt3 = min(dt3,dt)

        dt = min(dt1, dt2, dt3)
        if dt == float('inf'):
            break

        # advance running jobs
        for j in R:
            j.age += dt
        # output ages and ranks at this event
        snapshot = [j.age for j in jobs]
        print(snapshot)
        snapshot_list.append(snapshot)
    return snapshot_list


initial_ages = [j.age for j in jobs]
snapshots = simulate_events(jobs)
viz = SnapshotVisualizer(rank_data, initial_ages)
for snap in snapshots:
    viz.add_snapshot(snap)
viz.show()
