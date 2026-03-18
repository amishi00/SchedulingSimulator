import job_queue
import random
EPS = 1e-6

def rank_function(age):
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
        target_age = rank_inverse(j.age,rank,rank_function)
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


# 1. Setup Jobs (All arrive at t=0)
random.seed(42)  # Seeded so you get the exact same results if you run it
jobs = []

for i in range(1, 1001):
    # Give each job a random size between 0.1 and 20.0
    random_size = random.uniform(0.1, 20.0)
    job = job_queue.Job(id=i, arrival_time=0.0, size=random_size, age=0.0, remaining=random_size, start=None, end=None)
    jobs.append(job)

S = list(jobs)
t = 0.0
loop_iterations = 0

print("Starting simulation...")
#jobs = [
#    job_queue.Job(id=1, arrival_time=0.0, size=1.0, age=0.0, remaining=1.0, start=None, end=None),
#]

#S = list(jobs)
#t = 0.0


# 2. Main Simulation Loop
count = 0
while S:
    count += 1
    if count % 100 == 0:
        print(count)
    # --- A. Determine who runs ---
    best_rank = min(rank_function(j.age) for j in S)
    R = [j for j in S if rank_function(j.age) == best_rank]
    waiting = [j for j in S if rank_function(j.age) > best_rank]
    n = len(R)

    # --- B. Compute Next Interesting Times ---
    
    # 1. Time of Potential Completion (TPC)
    time_to_complete = min(j.remaining for j in R) * n
    TPC = t + time_to_complete

    # 2. Time of Potential Service Change (TPSC) via Inverse Logic
    TPSC = float('inf')

    if waiting:
        # Identify the threat level in the waiting room
        target_rank = min(rank_function(w.age) for w in waiting)
        dt_to_rank = time_to_rank(R, target_rank)
        if dt_to_rank < float('inf'):
            TPSC = t + dt_to_rank

    # --- C. Fast-Forward Time ---
    t_next = min(TPC, TPSC)
    dt = t_next - t
    


    # --- D. Update State ---
    if R and dt > 0:
        for j in R:
            j.age += dt / n
            j.remaining -= dt / n
            
    t = t_next

    # --- E. Process Completions ---
    for j in list(R):
        if j.remaining <= EPS:
            j.end = t
            S.remove(j)

# 3. Compute Delays


print("FINAL JOB DELAYS:")
total_delay = 0

for j in jobs:
    delay = j.end - j.arrival_time
    total_delay += delay
    # print(f"Job {j.id} (Size {j.size}): Finished at t={j.end:.2f} -> Delay = {delay:.2f}")
    # Uncomment this if there are not a lot of jobs

print(f"Mean Delay: {total_delay / len(jobs):.2f}")