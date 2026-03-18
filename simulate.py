import heapq
import sys
import numpy as np
from collections import deque 

# Job class
class Job:
    def __init__(self, jid, arrival, size):
        self.jid = jid
        self.arrival = arrival
        self.size = size
        self.remaining = size
        self.attained = 0.0
        self.completion_time = None


# Reads arrival file
def read_arrivals(filename):
    jobs = []
    with open(filename, "r") as f:
        for i, line in enumerate(f):
            arrival, size = map(float, line.strip().split(","))
            jobs.append(Job(i, arrival, size))
    return jobs


def simulate_fcfs(jobs):
    current_time = 0.0
    for job in jobs:
        start_time = max(current_time, job.arrival)
        job.completion_time = start_time + job.size
        current_time = job.completion_time
    return jobs

def simulate_plcfs(jobs):
    time = 0.0
    stack = []
    i = 0
    n = len(jobs)

    while i < n or stack:
        if not stack:
            time = max(time, jobs[i].arrival)
            stack.append(jobs[i])
            i += 1

        current = stack.pop()

        next_arrival = jobs[i].arrival if i < n else float('inf')

        if time + current.remaining <= next_arrival:
            time += current.remaining
            current.remaining = 0
            current.completion_time = time
        else:
            run_time = next_arrival - time
            current.remaining -= run_time
            time = next_arrival

            stack.append(current)    
            stack.append(jobs[i])    
            i += 1

    return jobs
def simulate_srpt(jobs):
    time = 0.0
    i = 0
    n = len(jobs)

    heap = [] 
    completed = []

    while i < n or heap:

        if not heap:
            time = max(time, jobs[i].arrival)
            heapq.heappush(heap, (jobs[i].remaining, jobs[i].jid, jobs[i]))
            i += 1

        remaining, _, current = heapq.heappop(heap)

        next_arrival = jobs[i].arrival if i < n else float('inf')

        if time + remaining <= next_arrival:
            time += remaining
            current.remaining = 0
            current.completion_time = time
            completed.append(current)
        else:
            run_time = next_arrival - time
            current.remaining -= run_time
            time = next_arrival

            heapq.heappush(heap, (current.remaining, current.jid, current))

            if i<n:
                heapq.heappush(heap, (jobs[i].remaining, jobs[i].jid, jobs[i]))
                i += 1

    return completed


def simulate_las(jobs):
    EPS = 1e-9

    time = 0.0
    i = 0
    n = len(jobs)

    waiting = []      # all active jobs
    completed = []

    while i < n or waiting:

        # Add all arrivals at current time
        while i < n and jobs[i].arrival <= time + EPS:
            waiting.append(jobs[i])
            i += 1

        # If empty system, jump to next arrival
        if not waiting:
            time = jobs[i].arrival
            continue

        # Find minimum attained service
        min_attained = min(job.attained for job in waiting)

        # R = jobs tied for minimum attained
        R = [job for job in waiting if abs(job.attained - min_attained) < EPS]
        k = len(R)

        # --- Compute next possible event times ---

        # 1) Next completion among R
        min_remaining = min(job.remaining for job in R)
        time_to_completion = k * min_remaining

        # 2) Next arrival
        if i < n:
            time_to_arrival = jobs[i].arrival - time
        else:
            time_to_arrival = float('inf')

        # 3) Next tier change (another job catches up)
        outside = [job for job in waiting if job not in R]
        if outside:
            next_tier = min(job.attained for job in outside)
            time_to_tier = k * (next_tier - min_attained)
        else:
            time_to_tier = float('inf')

        # Next event time increment
        dt = min(time_to_completion, time_to_arrival, time_to_tier)

        # Advance all jobs in R at rate 1/k
        for job in R:
            job.remaining -= dt / k
            job.attained  += dt / k

        time += dt

        # Handle completions
        for job in R[:]:
            if job.remaining <= EPS:
                job.completion_time = time
                waiting.remove(job)
                completed.append(job)

    return completed

# Delay histogram output
def write_delay_histogram(jobs, output_file, bin_width=0.1):
    delays = [j.completion_time - j.arrival for j in jobs]
    max_delay = max(delays)

    bins = np.arange(0, max_delay + bin_width, bin_width)
    hist, edges = np.histogram(delays, bins=bins)

    with open(output_file, "w") as f:
        for i in range(len(hist)):
            f.write(f"{edges[i]},{hist[i]}\n")


if __name__ == "__main__":
    arrival_file = sys.argv[1]
    policy = sys.argv[2]
    output_file = sys.argv[3]

    jobs = read_arrivals(arrival_file)
    if policy == "FCFS":
        completed_jobs = simulate_fcfs(jobs)
    elif policy == "SRPT":
        completed_jobs = simulate_srpt(jobs)
    elif policy == "LAS":
        completed_jobs = simulate_las(jobs)
    elif policy == "PLCFS":
        completed_jobs = simulate_plcfs(jobs)

    delays = [j.completion_time - j.arrival for j in completed_jobs]
    mean_delay = sum(delays) / len(delays)
    print("Mean delay:", mean_delay)
    write_delay_histogram(completed_jobs, output_file)

    print("Simulation complete.")
