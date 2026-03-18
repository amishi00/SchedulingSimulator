import numpy as np
import visualizer
import job_queue

EPS = 1e-6

# Load data
data = np.loadtxt('arrival_process_2.txt', delimiter=",")
data = data[data[:, 0].argsort(kind="stable")]
arrivals = data[:, 0]
job_sizes = data[:, 1]

# Discrete Rank Definitions
# Format: (age_threshold, rank_value)
rank_data = [
    (0.0, 1),           # Age 0 to 2.0 -> Rank 1
    (2.0, 2),           # Age 2.0 to 5.0 -> Rank 2
    (5.0, 0),           # Age 5.0 to inf -> Rank 0 (highest priority)
    (float('inf'), 0)   # Catch-all boundary
]


#1. Rank Functions

def rank_las(job, t):
    return job.age

def rank_srpt(job, t):
    return job.remaining

def rank_fcfs(job, t):
    return job.arrival_time

def rank_discrete(job, t):
    current_rank = rank_data[0][1]
    for a, r in rank_data:
        if job.age >= a - EPS:
            current_rank = r
        else:
            break
    return current_rank

# 
# 2. Pick Best Rank Helper 
# 

def pick_best_rank(S, t, rank_fn):
    if not S:
        return []
    ranks = [rank_fn(j, t) for j in S]
    min_rank = min(ranks)
    return [j for j, r in zip(S, ranks) if abs(r - min_rank) < EPS]

# 
# 3. TPSC Functions 
#

def compute_tpsc_las(S, R, t, n):
    if not R:
        return float('inf')
    
    # Snap ages in R to prevent floating point drift
    min_age_r = min(j.age for j in R)
    for j in R:
        j.age = min_age_r
        
    outside_R = [j for j in S if j not in R]
    if not outside_R:
        return float('inf')
        
    min_age_waiting = min(j.age for j in outside_R)
    if min_age_r >= min_age_waiting - EPS:
        return t  # immediate change
    return t + n * (min_age_waiting - min_age_r)

def compute_tpsc_srpt(S, R, t, n):
    return float('inf')

def compute_tpsc_fcfs(S, R, t, n):
    return float('inf')

def compute_tpsc_discrete(S, R, t, n):
    if not R:
        return float('inf')
        
    tpsc = float('inf')
    for job in R:
        next_threshold = float('inf')
        for a, r in rank_data:
            if job.age < a - EPS:
                next_threshold = a
                break
                
        distance_to_threshold = next_threshold - job.age
        tpsc = min(tpsc, t + n * distance_to_threshold)
        
    return tpsc


# 4. Choose Policy 


# Change these two pointers to test different policies
rank_fn = rank_las
compute_tpsc = compute_tpsc_las


# 5. Main Simulation Setup & Loop 


jobs = []
for x in range(len(arrivals)):
    job = job_queue.Job(id=x, arrival_time=arrivals[x], size=job_sizes[x],
                        age=0.0, remaining=job_sizes[x], start=None, end=None)
    jobs.append(job)

current_time = 0.0
counter = 0
S = []  # all jobs in system
R = []  # jobs currently being served

while counter < len(jobs) or S:

    # 1. If system empty, jump to next arrival
    if not S:
        if counter >= len(jobs):
            break
        current_time = jobs[counter].arrival_time
        S.append(jobs[counter])
        counter += 1
        R = pick_best_rank(S, current_time, rank_fn)

    # Track start time for jobs in R
    for job in R:
        if job.start is None:
            job.start = current_time

    n = len(R) if R else 0

    # 2A. Next arrival time
    if counter < len(jobs):
        time_potential_arrival = jobs[counter].arrival_time
    else:
        time_potential_arrival = float('inf')

    # 2B. Next completion time
    if not R:
        time_potential_complete = float('inf')
    else:
        time_potential_complete = float('inf')
        for job in R:
            finish_time = current_time + n * job.remaining
            time_potential_complete = min(time_potential_complete, finish_time)

    # 2C. Next service change time
    time_potential_service_change = compute_tpsc(S, R, current_time, n)

    # 3. Jump to next event
    t_next = min(time_potential_arrival, time_potential_complete, time_potential_service_change)
    dt = t_next - current_time

    # 4. Advance time and update served jobs
    if R and dt > 0:
        for job in R:
            job.age       += dt / n
            job.remaining -= dt / n
            
    current_time = t_next

    # 5. Process all events at t
    # Arrivals
    while counter < len(jobs) and jobs[counter].arrival_time <= current_time:
        S.append(jobs[counter])
        counter += 1

    # Completions
    for job in list(R):  # Iterate over a copy to safely remove items
        if job.remaining <= EPS:
            job.end = current_time
            if job in S:
                S.remove(job)
            if job in R:
                R.remove(job)

    # Re-pick served jobs based on new system state
    R = pick_best_rank(S, current_time, rank_fn)



job_delays = np.array([job.end - job.arrival_time for job in jobs], dtype=float)
print(f"Mean Response Time: {np.mean(job_delays):.4f}")

output_name = rank_fn.__name__ 
visualizer.bin(output_name, job_delays, 0.1)
visualizer.visualize(f'{output_name}.txt')