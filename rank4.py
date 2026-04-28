import piecewise_increasing_sim
from scipy.optimize import bisect
import job_queue
from scipy.optimize import bisect

#Computes the total time needed for ALL jobs to reach a given rank.
def total_time_to_rank(rank, rank_data_list, jobs):
    """Total time for all jobs to reach rank, summed across jobs."""
    total = 0
    for rank_data, job in zip(rank_data_list, jobs):
        total += piecewise_increasing_sim.rank_inv(job.age, rank, rank_data) - job.age
    return total


def cost(k, lowest_jobs):
    total = 0
    for i, rd, age in lowest_jobs[:k]:
        for (a, r) in rd:
            if a > age + piecewise_increasing_sim.EPS:
                total += a - age  # each job's own NEXT breakpoint
                break
    return total

def advance_lowest_jobs(remaining, rank_data_list, result_ages, min_rank):
    # find lowest rank jobs
    lowest_jobs = []
    for i, (rd, age) in enumerate(zip(rank_data_list, result_ages)):
        if abs(piecewise_increasing_sim.apply_rank_func(rd, age) - min_rank) <= piecewise_increasing_sim.EPS:
            lowest_jobs.append((i, rd, age))
    
    # right now sorts by age, MUST SORT BY RANK INSTEAD
    lowest_jobs.sort(key=lambda x: x[2])    
    # bisect on k = max number of lowest rank jobs advanceable within remaining
    lo_k, hi_k = 0, len(lowest_jobs)
    while lo_k < hi_k:
        mid_k = (lo_k + hi_k + 1) // 2
        if cost(mid_k, lowest_jobs) <= remaining:
            lo_k = mid_k
        else:
            hi_k = mid_k - 1
    print(f"smallest amount of jobs able to run to fill excess is {lo_k }")
    # advance lo_k jobs fully, partial advance on job lo_k
    t_remaining = remaining - cost(lo_k, lowest_jobs)
    print(f"there is still {t_remaining} left")
    #update ONE lowest job with this remaning time
    for idx, (i, rd, age) in enumerate(lowest_jobs):
        if idx < lo_k:
            for (a, r) in rd:
                if a > age + piecewise_increasing_sim.EPS:
                    result_ages[i] = a
                    break
        elif idx == lo_k:
            result_ages[i] += t_remaining
            break
    
    return result_ages

def find_rank_after_time(T, rank_data_list, jobs):
    # find minimum rank of all jobs (start with this job)
    min_rank = min(piecewise_increasing_sim.apply_rank_func(rd, job.age) 
                for rd, job in zip(rank_data_list, jobs))

    # List of sorted ranks that are greater than min rank
    all_ranks = sorted(set(
        r for rd, job in zip(rank_data_list, jobs) 
        for (a, r) in rd 
        if r > min_rank + piecewise_increasing_sim.EPS
    ))
    
    # Search for target rank
    lo, hi = 0, len(all_ranks) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        t = total_time_to_rank(all_ranks[mid], rank_data_list, jobs)
        if t <= T:
            lo = mid  
        else:
            hi = mid - 1
    
    # After ending, might still not be exactly T:
    target_rank = all_ranks[lo]
    closest_time = total_time_to_rank(target_rank, rank_data_list, jobs)

    if closest_time > T:
        print("overshot")
        if lo == 0:
            # no rank reachable at all, advance lowest job partially
            result_ages = [job.age for job in jobs]
            result_ages = advance_lowest_jobs(T, rank_data_list, result_ages, min_rank)
            return min_rank, result_ages
        else:
            # all_ranks[lo-1] is guaranteed reachable
            target_rank = all_ranks[lo - 1]
            closest_time = total_time_to_rank(target_rank, rank_data_list, jobs)
            result_ages = [piecewise_increasing_sim.rank_inv(job.age, target_rank, rd)
                          for rd, job in zip(rank_data_list, jobs)]
            remaining = T - closest_time
            if remaining > piecewise_increasing_sim.EPS:
                new_min_rank = min(piecewise_increasing_sim.apply_rank_func(rd, age)
                                  for rd, age in zip(rank_data_list, result_ages))
                result_ages = advance_lowest_jobs(remaining, rank_data_list, result_ages, new_min_rank)
            return target_rank, result_ages

    # Else there is excess time that could be used
    result_ages = [piecewise_increasing_sim.rank_inv(job.age, target_rank, rd)
                for rd, job in zip(rank_data_list, jobs)]
    print(result_ages)
    remaining = T - closest_time
    if remaining > piecewise_increasing_sim.EPS:
        print("excess time left")
        new_min_rank = min(piecewise_increasing_sim.apply_rank_func(rd, age)
                          for rd, age in zip(rank_data_list, result_ages))
        result_ages = advance_lowest_jobs(remaining, rank_data_list, result_ages, new_min_rank)

    return target_rank, result_ages

rank_data_1 = [
    (0.0, 3),
    (2.0, 4),
    (6.0, 5),
]

rank_data_2 = [
    (0.0, 2),
    (3.0, 4),
    (8.0, 5),
]

rank_data_list = [rank_data_1, rank_data_2]

jobs = [
    job_queue.SimpleJob(id=1, age=0.0),
    job_queue.SimpleJob(id=2, age=2.0),
]

# job1 age=0 → rank 3, will take 2 time to rach 4
# job2 age=2 → rank 0, time 1 to get to rank 4
# total time to rank 4 = 3

# job1 needs age=6 for rank 5 (dt=4)
# job2 needs age=8 for rank 5 (dt=5)
# total time to rank 5 = 12

# T = 3
# target_rank, result_ages = find_rank_after_time(T, rank_data_list, jobs)
# print(target_rank, result_ages)
# assert abs(target_rank - 4) < 0.01
# assert abs(result_ages[0] - 2.0) < 0.01
# assert abs(result_ages[1] - 3.0) < 0.01

# T = 12
# target_rank, result_ages = find_rank_after_time(T, rank_data_list, jobs)
# print(target_rank, result_ages)
# assert abs(target_rank - 5) < 0.01
# assert abs(result_ages[0] - 6.0) < 0.01
# assert abs(result_ages[1] - 8.0) < 0.01


T = 0.5 
target_rank, result_ages = find_rank_after_time(T, rank_data_list, jobs)
print(target_rank, result_ages)

# expect something like:
# [(1, 4), (3, 4), (3, 4), (12, 5), (12, 5)]
# T=3 -> idx points to rank 4 
# T=12 -> idx points to rank 5 
# print(events)