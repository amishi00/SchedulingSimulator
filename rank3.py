# EPS = 1e-6

# def rank_fn(age):
#     """Given an age, return the corresponding rank based on the defined rank_data."""
#     current_rank = rank_data[0][1]
#     for a, r in rank_data:
#         if age >= a - EPS:
#             current_rank = r
#         else:
#             break
#     return current_rank

# def rank_inverse(current_age, target_rank, rank_function):
#     """Given a current age and a target rank, compute the exact age threshold where the job would hit that rank."""
#     if rank_function(current_age) >= target_rank:
#         return current_age
#     for a, r in rank_data:
#         if a > current_age + EPS:
#             if r >= target_rank:
#                 return a
#     return float('inf')


# def time_to_rank(jobs,rank):
#     dt = 0
#     for j in jobs:
#         target_age = rank_inverse(j.age,rank,rank_fn)
#         dt += target_age - j.age
#     return dt
# # 
# # Monotonically increasing rank (larger number = worse priority)
# rank_data = [
#     (0.0, 3),
#     (2.0, 4),
#     (5.0, 5),
#     (10.0, 6),
#     (14.0, 7),
#     (20.0, 3),
#     (25, 5.1)
# ]


# import job_queue
# from snapshot_visualizer import SnapshotVisualizer

# jobs = [
#     job_queue.Job(id=1, arrival_time=0.0, size=7.0, age=0.0, remaining=float("inf"), start=None, end=None),
#     job_queue.Job(id=2, arrival_time=0.0, size=3.0, age=6.0, remaining=float("inf"), start=None, end=None),
#     job_queue.Job(id=3, arrival_time=0.0, size=5.0, age=2.0, remaining=float("inf"), start=None, end=None),
#     job_queue.Job(id=4, arrival_time=0.0, size=6.0, age=11.0, remaining=float("inf"), start=None, end=None),
# ]

# peaks = [(rank_data[i][0], rank_data[i][1]) for i in range(1,len(rank_data)-1) if rank_data[i][1] > rank_data[i-1][1] and rank_data[i][1] > rank_data[i+1][1]]
# valleys = [(rank_data[i][0], rank_data[i][1]) for i in range(1,len(rank_data)-1) if rank_data[i][1] < rank_data[i-1][1] and rank_data[i][1] < rank_data[i+1][1]]

# def time_to_next_peak(job):
#     for age_threshold, r in peaks:
#         if age_threshold > job.age + EPS:
#             return age_threshold - job.age
#     return float('inf')

# # def time_to_next_valley(j):
# #     for a, r in valleys:
# #         if a > j.age + EPS:
# #             return time_to_rank(jobs, r)
# #     return float('inf')


# def simulate_events(jobs):
#     """
#     At each event, advance running (lowest-rank) jobs and print a list of
#     (age, rank) for every job.  Stops when all jobs share the same rank.

#     Events (whichever comes first):
#       1. Running jobs reach the next lowest (waiting) rank.
#       2. A running job crosses a peak in rank_data.
#       3. A running job crosses a valley in rank_data.
#     """
#     snapshot_list = []
#     while True:
#         # --- who is running vs waiting ---
#         lowest = min(rank_fn(j.age) for j in jobs)
#         R       = [j for j in jobs if rank_fn(j.age) == lowest]
#         waiting = [j for j in jobs if rank_fn(j.age) > lowest]

#         # termination: all jobs have the same rank
#         if not waiting:
#             break

#         n = len(R)

#         # Event 1: running jobs reach the next lowest rank
#         target_rank = min(rank_fn(w.age) for w in waiting)
#         dt1 = time_to_rank(R, target_rank)

#         # Event 2: earliest peak any running job will cross
#         dt2 = float('inf')
#         for j in jobs:
#             dt = time_to_next_peak(j)
#             dt2 = min(dt2,dt)

#         # Event 3: earliest valley any running job will cross
#         # dt3 = float('inf')
#         # for j in jobs:
#         #     dt = time_to_next_valley(j)
#         #     dt3 = min(dt3,dt)

#         dt = min(dt1, dt2)
#         if dt == float('inf'):
#             break

#         if dt == dt1:
#             event_type = "Rank equalization"
#         elif dt == dt2:
#             event_type = "Peak crossing"
#         else:
#             event_type = "Unknown"

#         # advance running jobs
#         for j in R:
#             j.age += dt
#         # output ages and ranks at this event
#         snapshot = [j.age for j in jobs]
#         print(f"[{event_type}] {snapshot}")
#         snapshot_list.append((snapshot, event_type))
#     return snapshot_list


# initial_ages = [j.age for j in jobs]
# snapshots = simulate_events(jobs)
# viz = SnapshotVisualizer(rank_data, initial_ages)
# for snap, event_type in snapshots:
#     viz.add_snapshot(snap, event_type)
# viz.show()
import job_queue
from snapshot_visualizer import SnapshotVisualizer

EPS = 1e-6


def get_rank(age, rank_fn):
    current_r = rank_fn[0][1]
    for a, r in rank_fn:
        if age >= a - EPS:
            current_r = r
        else:
            break
    return current_r


def get_peaks(rank_data):
    peaks = []
    for i in range(1, len(rank_data) - 1):
        curr_a = rank_data[i][0]
        curr_rank = rank_data[i][1]
        prev_rank = rank_data[i - 1][1]
        next_rank = rank_data[i + 1][1]

        if curr_rank > prev_rank and curr_rank > next_rank:
            peaks.append((curr_a, curr_rank))
    return peaks


def rank_inv(age, target_rank, rank_fn):
    if get_rank(age, rank_fn) >= target_rank:
        return age

    for a, r in rank_fn:
        if a > age + EPS:
            if r >= target_rank:
                return a

    return float("inf")

def get_troughs(rank_data):
    troughs = []
    for i in range(1, len(rank_data) - 1):
        curr_a = rank_data[i][0]
        curr_rank = rank_data[i][1]
        prev_rank = rank_data[i - 1][1]
        next_rank = rank_data[i + 1][1]

        if curr_rank < prev_rank and curr_rank < next_rank:
            troughs.append((curr_a, curr_rank))

    return troughs


def time_to_rank(jobs, r, rank_fn):
    dt = 0.0
    for j in jobs:
        target_age = rank_inv(j.age, r, rank_fn)
        if target_age == float("inf"):
            return float("inf")
        dt += (target_age - j.age)
    return dt


# ----------------------------
# Setup
# ----------------------------

rank_data = [
    (0.0, 3),
    (2.0, 4),
    (5.0, 5),
    (10.0, 6),
    (float("inf"), 7),
]

# rank_data = [
#     (0,5),
#     (2, 3),
#     (3, 1),
#     (4, 10),
    
# ]

peaks_list = get_peaks(rank_data)

jobs = [
    job_queue.Job(id=1, arrival_time=0.0, size=7.0, age=0.0, remaining=float("inf"), start=None, end=None),
    job_queue.Job(id=2, arrival_time=0.0, size=3.0, age=2.0, remaining=float("inf"), start=None, end=None),
    job_queue.Job(id=3, arrival_time=0.0, size=5.0, age=5.0, remaining=float("inf"), start=None, end=None),
    job_queue.Job(id=4, arrival_time=0.0, size=6.0, age=10.0, remaining=float("inf"), start=None, end=None),
]

t = 0.0
S = list(jobs)
snapshots = []

print(f"Starting Batch Simulation for {len(jobs)} jobs ...\n")

# rank at time
"""
loop over all the ranks and use time to rank function to find the time to reach that rank.
Return the rank which is closest to the current rank and the time to reach that rank. This will be the next event. Use binary search.
"""

# ----------------------------
# Main Loop
# ----------------------------

while S:
    # --- A. Sorting ---
    lowest_rank = min(get_rank(j.age, rank_data) for j in S)
    R = [j for j in S if get_rank(j.age, rank_data) == lowest_rank]
    waiting_ranks = [get_rank(j.age, rank_data) for j in S if get_rank(j.age, rank_data) > lowest_rank]

    # --- B. Predict Next Events ---

    # 1. Threat (next_lowest_rank)
    dt_threat = float("inf")
    next_lowest_rank = None

    if waiting_ranks:
        next_lowest_rank = min(waiting_ranks)
        print([j.age for j in S])
        print(next_lowest_rank, "<-------")
        dt_threat = time_to_rank(R, next_lowest_rank, rank_data)

    # 2. Next Peak
    dt_inflection = float("inf")
    inflection_rank = None

    for j in R:
        for a, r in peaks_list:
            if a > j.age + EPS:
                cand_dt = time_to_rank(R, r, rank_data)
                if cand_dt < dt_inflection:
                    dt_inflection = cand_dt
                    inflection_rank = r
                break

    # 3. Completion
    finish_job = min(R, key=lambda j: j.remaining)
    #tpc_dt = finish_job.remaining

    # --- C. The Jump ---
    dt = min(dt_threat, dt_inflection)

    if dt == float("inf"):
        break

    t += dt

    # --- D. Identify exactly what event triggered the jump ---
    # Tie priority: Completion > Peak > Threat
    #if abs(dt - tpc_dt) < EPS:
        #event_str = "Completion"

    if abs(dt - dt_inflection) < EPS and dt_inflection != float("inf"):
        event_str = "Peak Reached"

    else:
        event_str = "Next Lowest Rank Reached"

    # --- E. Update States ---
    if dt > 0:
        if event_str == "Next Lowest Rank Reached":
            for j in R:
                target_age = rank_inv(j.age, next_lowest_rank, rank_data)
                dj = target_age - j.age

                j.age += dj
                j.remaining -= dj


        elif event_str == "Peak Reached":
            for j in R:
                target_age = rank_inv(j.age, inflection_rank, rank_data)
                dj = target_age - j.age

                j.age += dj
                j.remaining -= dj


        #elif event_str == "Completion":
            #dj = finish_job.remaining

            #finish_job.age += dj
            #finish_job.remaining = 0.0

    # Log Snapshot if it's an interesting jump
    if "Next Lowest Rank" in event_str or "Peak" in event_str or "Completion" in event_str:
        snap = {
            "time": round(t, 2),
            "event": event_str,
            "running_ids": [j.id for j in R if j.remaining > EPS],
            "state": [
                {
                    "id": j.id,
                    "age": round(j.age, 2),
                    "remaining": round(j.remaining, 2),
                    "rank": get_rank(j.age, rank_data),
                }
                for j in S if j.remaining > EPS
            ],
        }
        snapshots.append(snap)

    # --- F. Process Completions ---
    for j in list(S):
        if j.remaining <= EPS:
            j.remaining = 0.0
            j.end = t
            S.remove(j)


# ----------------------------
# Final Outputs
# ----------------------------

print("--- INTERESTING SNAPSHOTS ---")
viz = SnapshotVisualizer(rank_data, [])

for snap in snapshots:
    viz.add_snapshot([state["age"] for state in snap["state"]])
    print(f"\nTime: t = {snap['time']:.2f}")
    print(f"Event: {snap['event']}")

    running_ids_str = ", ".join(str(i) for i in snap["running_ids"])
    print(f"Running Jobs: [{running_ids_str}]")

    print("Job States:")
    for state in snap["state"]:
        running_mark = "*" if state["id"] in snap["running_ids"] else " "
        print(
            f"  {running_mark} Job {state['id']} | Age: {state['age']:>5.2f} | "
            f"Remaining: {state['remaining']:>5.2f} | Rank: {state['rank']}"
        )

#total_delay = sum(j.end - j.arrival_time for j in jobs)

print("\n" + "=" * 40)
print(f"Total Snapshots Logged: {len(snapshots)}")
#print(f"Mean Response Time: {total_delay / len(jobs):.4f}")
print("=" * 40)
viz.show()
