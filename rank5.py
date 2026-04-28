import piecewise_increasing_sim
import job_queue

EPS = piecewise_increasing_sim.EPS
# arrivals:
# do find rank after time where T = 

# -----------------------------
# Helpers
# -----------------------------

def next_max_rank_age(rd, age):
    """Return next age where job reaches max rank again."""
    max_rank = max(r for (_, r) in rd)
    for (a, r) in rd:
        if a > age + EPS and r == max_rank:
            return a
    return float("inf")


def total_time_to_rank(rank, rank_data_list, jobs):
    """Total time for all jobs to reach rank."""
    total = 0
    for rd, job in zip(rank_data_list, jobs):
        total += piecewise_increasing_sim.rank_inv(job.age, rank, rd) - job.age
    return total


def cost(k, jobs_with_bp):
    """Cost to advance first k jobs to their next max-rank breakpoint."""
    total = 0
    for i, rd, age, next_bp in jobs_with_bp[:k]:
        total += (next_bp - age)
    return total


# -----------------------------
# Core advancement logic
# -----------------------------

def advance_to_next_max_rank(remaining, rank_data_list, result_ages):

    # Step 1: find minimum rank
    min_rank = min(
        piecewise_increasing_sim.apply_rank_func(rd, age)
        for rd, age in zip(rank_data_list, result_ages)
    )

    jobs_with_bp = []

    # Step 2: ONLY include lowest-rank jobs
    for i, (rd, age) in enumerate(zip(rank_data_list, result_ages)):
        rank = piecewise_increasing_sim.apply_rank_func(rd, age)

        if abs(rank - min_rank) <= EPS:
            next_bp = next_max_rank_age(rd, age)
            jobs_with_bp.append((i, rd, age, next_bp))

    # Step 3: sort by breakpoint distance (within lowest-rank jobs)
    jobs_with_bp.sort(key=lambda x: x[2])

    # Binary search on k
    lo_k, hi_k = 0, len(jobs_with_bp)
    while lo_k < hi_k:
        mid_k = (lo_k + hi_k + 1) // 2
        if cost(mid_k, jobs_with_bp) <= remaining:
            lo_k = mid_k
        else:
            hi_k = mid_k - 1

    print(f"max jobs reaching next max-rank breakpoint = {lo_k}")

    t_remaining = remaining - cost(lo_k, jobs_with_bp)
    print(f"remaining time after full advances = {t_remaining}")

    # Apply updates
    for idx, (i, rd, age, next_bp) in enumerate(jobs_with_bp):
        if idx < lo_k:
            if next_bp < float("inf"):
                result_ages[i] = next_bp
        elif idx == lo_k:
            result_ages[i] += t_remaining
            break

    return result_ages


# -----------------------------
# Main function
# -----------------------------

def find_rank_after_time(T, rank_data_list, jobs):

    # Step 1: current minimum rank
    min_rank = min(
        piecewise_increasing_sim.apply_rank_func(rd, job.age)
        for rd, job in zip(rank_data_list, jobs)
    )

    # Step 2: candidate ranks
    all_ranks = sorted(set(
        r for rd, job in zip(rank_data_list, jobs)
        for (a, r) in rd
        if r > min_rank + EPS
    ))

    if not all_ranks:
        result_ages = [job.age for job in jobs]
        result_ages = advance_to_next_max_rank(T, rank_data_list, result_ages)
        return min_rank, result_ages

    # Step 3: binary search on rank
    lo, hi = 0, len(all_ranks) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        t = total_time_to_rank(all_ranks[mid], rank_data_list, jobs)
        if t <= T:
            lo = mid
        else:
            hi = mid - 1

    target_rank = all_ranks[lo]
    closest_time = total_time_to_rank(target_rank, rank_data_list, jobs)

    # Step 4: overshoot case
    if closest_time > T:
        print("overshot")

        if lo == 0:
            result_ages = [job.age for job in jobs]
            result_ages = advance_to_next_max_rank(T, rank_data_list, result_ages)
            return min_rank, result_ages

        target_rank = all_ranks[lo - 1]
        closest_time = total_time_to_rank(target_rank, rank_data_list, jobs)

        result_ages = [
            piecewise_increasing_sim.rank_inv(job.age, target_rank, rd)
            for rd, job in zip(rank_data_list, jobs)
        ]

        remaining = T - closest_time

        if remaining > EPS:
            result_ages = advance_to_next_max_rank(
                remaining, rank_data_list, result_ages
            )

        return target_rank, result_ages

    # Step 5: exact or undershoot
    result_ages = [
        piecewise_increasing_sim.rank_inv(job.age, target_rank, rd)
        for rd, job in zip(rank_data_list, jobs)
    ]

    remaining = T - closest_time

    if remaining > EPS:
        print("excess time left")
        result_ages = advance_to_next_max_rank(
            remaining, rank_data_list, result_ages
        )

    return target_rank, result_ages


# -----------------------------
# Example test
# -----------------------------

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


T = 0.5
target_rank, result_ages = find_rank_after_time(T, rank_data_list, jobs)

print("Final:", target_rank, result_ages)

T = 12
target_rank, result_ages = find_rank_after_time(T, rank_data_list, jobs)
print(target_rank, result_ages)
assert abs(target_rank - 5) < 0.01
assert abs(result_ages[0] - 6.0) < 0.01
assert abs(result_ages[1] - 8.0) < 0.01