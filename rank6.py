import piecewise_increasing_sim
import job_queue

EPS = 1e-6


def refresh_job(job):
    job.age = min(job.age, job.size)
    job.remaining = max(0.0, job.size - job.age)
    if job.remaining <= EPS:
        job.remaining = 0.0


def is_complete(job):
    return job.remaining <= EPS


def total_time_to_rank(rank, rank_data, jobs):
    """Total time for all unfinished jobs to reach rank, summed across jobs."""
    total = 0.0
    for job in jobs:
        if is_complete(job):
            continue
        target_age = piecewise_increasing_sim.rank_inv(job.age, rank, rank_data)
        target_age = min(target_age, job.size)
        total += max(0.0, target_age - job.age)
    return total


def alt_rank_inv(age, target_rank, rank_data):
    """
    Returns the next age > current age where the job again has rank >= target_rank.
    Returns None if there is no such future age.
    """
    if piecewise_increasing_sim.apply_rank_func(rank_data, age) > target_rank:
        return age

    for (a, r) in rank_data:
        if a > age + EPS and r >= target_rank - 1e-10:
            return a
    return None


def next_breakpoint_after(age, rank_data):
    """Returns the next breakpoint age after 'age', or None if there isn't one."""
    for (a, _) in rank_data:
        if a > age + EPS:
            return a
    return None


def next_stop_age(age, job, rank_data):
    """
    Earliest age where this job must stop in leftover processing:
      - next rank breakpoint
      - completion
    """
    nxt = next_breakpoint_after(age, rank_data)
    if nxt is None:
        return job.size
    return min(nxt, job.size)


def advance_lowest_jobs(remaining, rank_data, jobs, result_ages, min_rank):
    """
    Spend 'remaining' units of time only on the jobs currently at the minimum rank.

    Tie-break:
      1. smaller age first
      2. earlier arrival first
      3. smaller id for determinism

    Completion-aware:
      a job stops either at its next rank breakpoint or at completion, whichever is earlier.
    """
    lowest_jobs = []
    for i, age in enumerate(result_ages):
        if jobs[i].size <= age + EPS:
            continue
        if abs(piecewise_increasing_sim.apply_rank_func(rank_data, age) - min_rank) <= EPS:
            lowest_jobs.append((i, jobs[i], age))

    lowest_jobs.sort(key=lambda x: (x[2], x[1].arrival_time, x[1].id))

    def k_cost(k):
        total = 0.0
        for _, job, age in lowest_jobs[:k]:
            stop_age = next_stop_age(age, job, rank_data)
            total += max(0.0, stop_age - age)
        return total

    lo_k, hi_k = 0, len(lowest_jobs)
    while lo_k < hi_k:
        mid_k = (lo_k + hi_k + 1) // 2
        if k_cost(mid_k) <= remaining + EPS:
            lo_k = mid_k
        else:
            hi_k = mid_k - 1

    t_remaining = remaining - k_cost(lo_k)

    for idx, (i, job, age) in enumerate(lowest_jobs):
        stop_age = next_stop_age(age, job, rank_data)

        if idx < lo_k:
            result_ages[i] = stop_age

        elif idx == lo_k:
            result_ages[i] = min(age + t_remaining, stop_age)
            break

    return result_ages


def find_rank_after_time(T, rank_data, jobs):
    """
    Advance the given currently-running unfinished jobs by a total of T units of processing time.
    Returns (target_rank_reached, new_ages).

    This keeps the old model:
      - binary search highest reachable threshold rank
      - jump jobs to that threshold
      - spend leftover on lowest-rank jobs

    But every move is capped at completion.
    """
    active_jobs = [j for j in jobs if not is_complete(j)]

    if T <= EPS or not active_jobs:
        current_rank = min(
            (piecewise_increasing_sim.apply_rank_func(rank_data, j.age) for j in active_jobs),
            default=0,
        )
        return current_rank, [j.age for j in active_jobs]

    min_rank = min(piecewise_increasing_sim.apply_rank_func(rank_data, job.age) for job in active_jobs)

    all_ranks = sorted(set(r for (_, r) in rank_data if r > min_rank + EPS))

    if not all_ranks:
        result_ages = [job.age for job in active_jobs]
        result_ages = advance_lowest_jobs(T, rank_data, active_jobs, result_ages, min_rank)
        return min_rank, result_ages

    lo, hi = 0, len(all_ranks) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        t = total_time_to_rank(all_ranks[mid], rank_data, active_jobs)
        if t <= T + EPS:
            lo = mid
        else:
            hi = mid - 1

    target_rank = all_ranks[lo]
    closest_time = total_time_to_rank(target_rank, rank_data, active_jobs)

    if closest_time > T + EPS:
        if lo == 0:
            result_ages = [job.age for job in active_jobs]
            result_ages = advance_lowest_jobs(T, rank_data, active_jobs, result_ages, min_rank)
            return min_rank, result_ages

        target_rank = all_ranks[lo - 1]
        closest_time = total_time_to_rank(target_rank, rank_data, active_jobs)

        result_ages = [
            min(piecewise_increasing_sim.rank_inv(job.age, target_rank, rank_data), job.size)
            for job in active_jobs
        ]

        remaining = T - closest_time
        if remaining > EPS:
            unfinished_pairs = [
                (job, age) for job, age in zip(active_jobs, result_ages) if age < job.size - EPS
            ]
            if unfinished_pairs:
                new_min_rank = min(
                    piecewise_increasing_sim.apply_rank_func(rank_data, age)
                    for _, age in unfinished_pairs
                )
                result_ages = advance_lowest_jobs(
                    remaining, rank_data, active_jobs, result_ages, new_min_rank
                )

        return target_rank, result_ages

    result_ages = [
        min(piecewise_increasing_sim.rank_inv(job.age, target_rank, rank_data), job.size)
        for job in active_jobs
    ]
    remaining = T - closest_time

    if remaining > EPS:
        max_rank_val = max(r for (_, r) in rank_data)

        if target_rank >= max_rank_val - EPS:
            jobs_by_arrival = sorted(
                enumerate(active_jobs),
                key=lambda x: (x[1].arrival_time, x[1].id),
            )

            for i, job in jobs_by_arrival:
                if result_ages[i] >= job.size - EPS:
                    continue

                next_age = alt_rank_inv(result_ages[i], target_rank, rank_data)

                if next_age is None:
                    new_age = min(result_ages[i] + remaining, job.size)
                    used = new_age - result_ages[i]
                    result_ages[i] = new_age
                    remaining -= used
                    if remaining <= EPS:
                        break
                    continue

                next_age = min(next_age, job.size)
                dt = next_age - result_ages[i]

                if dt > remaining + EPS:
                    result_ages[i] = min(result_ages[i] + remaining, next_age)
                    remaining = 0.0
                    break

                remaining -= max(0.0, dt)
                result_ages[i] = next_age

                if remaining <= EPS:
                    break

        else:
            unfinished_pairs = [
                (job, age) for job, age in zip(active_jobs, result_ages) if age < job.size - EPS
            ]
            if unfinished_pairs:
                new_min_rank = min(
                    piecewise_increasing_sim.apply_rank_func(rank_data, age)
                    for _, age in unfinished_pairs
                )
                result_ages = advance_lowest_jobs(
                    remaining, rank_data, active_jobs, result_ages, new_min_rank
                )

    return target_rank, result_ages


def has_completion(active_jobs, result_ages):
    return any(new_age >= job.size - EPS for job, new_age in zip(active_jobs, result_ages))


def find_first_completion_event(budget, rank_data, active_jobs):
    """
    Bisect on elapsed service time inside [0, budget] to find the earliest time
    when any currently active job completes.

    Returns (used_dt, result_ages) or None if no completion happens within budget.
    """
    if budget <= EPS or not active_jobs:
        return None

    _, ages_at_budget = find_rank_after_time(budget, rank_data, active_jobs)
    if not has_completion(active_jobs, ages_at_budget):
        return None

    lo = 0.0
    hi = budget
    best_ages = ages_at_budget

    for step in range(60):
        mid = 0.5 * (lo + hi)
        _, ages_at_mid = find_rank_after_time(mid, rank_data, active_jobs)
        completed = has_completion(active_jobs, ages_at_mid)



        if completed:
            hi = mid
            best_ages = ages_at_mid
        else:
            lo = mid


    return hi, best_ages


def apply_new_ages(active_jobs, new_ages, interval_start, used_dt):
    for job, new_age in zip(active_jobs, new_ages):
        old_age = job.age

        if new_age > old_age + EPS and job.start < 0:
            job.start = interval_start

        if new_age >= job.size - EPS:
            new_age = job.size

        job.age = new_age
        refresh_job(job)

        if is_complete(job) and job.end < 0:
            print(
                f"DEBUG COMPLETION job={job.id}: "
                f"interval_start={interval_start:.12f}, used_dt={used_dt:.12f}, "
                f"end_time={interval_start + used_dt:.12f}, "
                f"old_age={old_age:.12f}, new_age={new_age:.12f}, size={job.size:.12f}"
            )
            job.end = interval_start + used_dt


def sim_arrival(jobs, rank_data, total_time):
    """
    Simulate arrivals up to 'total_time', with exact completion timestamps.

    We still use the old rank-based jump logic to evolve jobs, but inside each
    pre-arrival interval we bisect on elapsed service time to stop exactly at the
    first completion event.
    """
    for job in jobs:
        refresh_job(job)

    time_passed = 0.0
    jobs_sorted = sorted(jobs, key=lambda x: (x.arrival_time, x.id))

    current_jobs = []
    next_idx = 0

    while next_idx < len(jobs_sorted) and jobs_sorted[next_idx].arrival_time <= time_passed + EPS:
        job = jobs_sorted[next_idx]
        if not is_complete(job):
            current_jobs.append(job)
        else:
            if job.start < 0:
                job.start = job.arrival_time
            if job.end < 0:
                job.end = job.arrival_time
        next_idx += 1

    while time_passed < total_time - EPS:
        next_arrival_time = (
            jobs_sorted[next_idx].arrival_time
            if next_idx < len(jobs_sorted)
            else float("inf")
        )

        boundary = min(total_time, next_arrival_time)

        while current_jobs and time_passed < boundary - EPS:
            active_jobs = [j for j in current_jobs if not is_complete(j)]
            if not active_jobs:
                current_jobs = []
                break

            budget = boundary - time_passed
            old_ages = [j.age for j in active_jobs]

            first_completion = find_first_completion_event(budget, rank_data, active_jobs)

            if first_completion is None:
                _, result_ages = find_rank_after_time(budget, rank_data, active_jobs)
                used_dt = sum(
                    max(0.0, new_age - old_age)
                    for old_age, new_age in zip(old_ages, result_ages)
                )
            else:
                used_dt, result_ages = first_completion

            # DEBUG
            print("\nDEBUG INTERVAL")
            print(
                f"  absolute_start={time_passed:.12f}, boundary={boundary:.12f}, "
                f"budget={budget:.12f}, used_dt={used_dt:.12f}"
            )
            if first_completion is None:
                print("  no completion in this interval")
            else:
                print(f"  completion found at absolute time {time_passed + used_dt:.12f}")

            for j in active_jobs:
                print(
                    f"  ACTIVE BEFORE job={j.id} arrival={j.arrival_time} "
                    f"age={j.age:.12f} size={j.size:.12f} remaining={j.remaining:.12f} "
                    f"start={j.start:.12f} end={j.end:.12f}"
                )

            for j, old_age, new_age in zip(active_jobs, old_ages, result_ages):
                print(
                    f"  RESULT job={j.id}: old_age={old_age:.12f} -> new_age={new_age:.12f} "
                    f"complete_after_step={new_age >= j.size - EPS}"
                )

            if used_dt <= EPS:
                break

            apply_new_ages(active_jobs, result_ages, time_passed, used_dt)
            time_passed += used_dt

            current_jobs = [j for j in current_jobs if not is_complete(j)]

            if first_completion is None:
                break

        if not current_jobs and time_passed < boundary - EPS:
            time_passed = boundary

        while next_idx < len(jobs_sorted) and jobs_sorted[next_idx].arrival_time <= time_passed + EPS:
            job = jobs_sorted[next_idx]
            if not is_complete(job):
                current_jobs.append(job)
            else:
                if job.start < 0:
                    job.start = job.arrival_time
                if job.end < 0:
                    job.end = job.arrival_time
            next_idx += 1

        if not current_jobs and next_idx >= len(jobs_sorted):
            break

    return [job.age for job in jobs]


if __name__ == "__main__":
    def make_job(id, arrival_time, size, age=0.0):
        remaining = max(0.0, size - age)
        return job_queue.Job(
            id=id,
            arrival_time=arrival_time,
            size=size,
            age=age,
            remaining=remaining,
            start=-1.0,
            end=-1.0,
        )

    def check_close(actual, expected, msg, tol=1e-6):
        assert abs(actual - expected) < tol, f"{msg}: expected {expected}, got {actual}"

    def print_jobs(label, jobs):
        print(label)
        for job in jobs:
            print(
                f"  id={job.id} age={job.age} remaining={job.remaining} "
                f"start={job.start} end={job.end}"
            )

    rank_data = [
        (0.0, 2),
        (3.0, 5),
        (6.0, 3),
        (10.0, 4),
    ]

    jobs = [
        make_job(1, 0.0, 100.0),
        make_job(2, 1.0, 100.0),
        make_job(3, 2.0, 100.0),
    ]

    T = 9.0
    result_ages = sim_arrival(jobs, rank_data, T)
    print(f"Test 1 ages={result_ages}")
    print_jobs("Test 1 job states:", jobs)

    check_close(result_ages[0], 3.0, "Test 1 job 1 age", 1e-3)
    check_close(result_ages[1], 3.0, "Test 1 job 2 age", 1e-3)
    check_close(result_ages[2], 3.0, "Test 1 job 3 age", 1e-3)

    for job in jobs:
        assert job.remaining > 0.0, f"Test 1 job {job.id} should not be complete"
        assert job.end < 0.0, f"Test 1 job {job.id} should not have an end time"

    print("Test 1 passed\n")

    rank_data = [
        (0.0, 2),
        (3.0, 5),
        (6.0, 3),
        (10.0, 5),
    ]

    jobs = [
        make_job(1, 0.0, 9.0),
        make_job(2, 1.0, 3.0),
        make_job(3, 2.0, 3.0),
    ]

    T = 15.0
    result_ages = sim_arrival(jobs, rank_data, T)
    print(f"Test 2 ages={result_ages}")
    print_jobs("Test 2 job states:", jobs)

    check_close(result_ages[0], 9.0, "Test 2 job 1 age", 1e-3)
    check_close(result_ages[1], 3.0, "Test 2 job 2 age", 1e-3)
    check_close(result_ages[2], 3.0, "Test 2 job 3 age", 1e-3)

    for job in jobs:
        check_close(job.remaining, 0.0, f"Test 2 job {job.id} remaining")
        assert job.start >= 0.0, f"Test 2 job {job.id} should have a start time"
        assert job.end >= 0.0, f"Test 2 job {job.id} should have an end time"

    print("Test 2 passed\n")

    rank_data = [
        (0.0, 1),
        (10.0, 2),
    ]

    jobs = [
        make_job(1, 0.0, 2.0),
        make_job(2, 5.0, 10.0),
    ]

    T = 6.0
    result_ages = sim_arrival(jobs, rank_data, T)
    print(f"Test 3 ages={result_ages}")
    print_jobs("Test 3 job states:", jobs)

    check_close(result_ages[0], 2.0, "Test 3 job 1 age")
    check_close(jobs[0].remaining, 0.0, "Test 3 job 1 remaining")
    check_close(jobs[0].end, 2.0, "Test 3 job 1 end", 1e-3)

    check_close(result_ages[1], 1.0, "Test 3 job 2 age")
    check_close(jobs[1].remaining, 9.0, "Test 3 job 2 remaining")
    assert jobs[1].end < 0.0, "Test 3 job 2 should not have an end time"

    print("Test 3 passed\n")

    rank_data = [
        (0.0, 1),
        (5.0, 2),
    ]

    jobs = [
        make_job(1, 0.0, 3.0, age=3.0),
        make_job(2, 0.0, 5.0, age=0.0),
    ]

    T = 2.0
    result_ages = sim_arrival(jobs, rank_data, T)
    print(f"Test 4 ages={result_ages}")
    print_jobs("Test 4 job states:", jobs)

    check_close(result_ages[0], 3.0, "Test 4 job 1 age")
    check_close(jobs[0].remaining, 0.0, "Test 4 job 1 remaining")
    check_close(jobs[0].start, 0.0, "Test 4 job 1 start")
    check_close(jobs[0].end, 0.0, "Test 4 job 1 end")

    check_close(result_ages[1], 2.0, "Test 4 job 2 age")
    check_close(jobs[1].remaining, 3.0, "Test 4 job 2 remaining")
    check_close(jobs[1].start, 0.0, "Test 4 job 2 start")
    assert jobs[1].end < 0.0, "Test 4 job 2 should not have an end time"

    print("Test 4 passed\n")

    rank_data = [
        (0.0, 1),
        (10.0, 2),
    ]

    jobs = [
        make_job(1, 0.0, 2.0),
        make_job(2, 0.0, 5.0),
    ]

    T = 7.0
    result_ages = sim_arrival(jobs, rank_data, T)
    print(f"Test 5 ages={result_ages}")
    print_jobs("Test 5 job states:", jobs)

    check_close(result_ages[0], 2.0, "Test 5 job 1 age")
    check_close(result_ages[1], 5.0, "Test 5 job 2 age")

    check_close(jobs[0].remaining, 0.0, "Test 5 job 1 remaining")
    check_close(jobs[1].remaining, 0.0, "Test 5 job 2 remaining")
    check_close(jobs[0].end, 2.0, "Test 5 job 1 end", 1e-3)
    check_close(jobs[1].end, 7.0, "Test 5 job 2 end", 1e-3)

    print("Test 5 passed\n")

    # DEBUG TEST
    print("\n=Debug Test\n")
    rank_data = [
        (0.0, 1),
        (3.0, 2),
        (6.0, 1),
        (8.0, 3),
    ]

    jobs = [
        make_job(1, 2.0, 12.0),
        make_job(2, 0.0, 7.0),
        make_job(3, 3.0, 5.0)
    ]

    T = 18.0
    result_ages = sim_arrival(jobs, rank_data, T)

    print("DEBUG final ages:", result_ages)
    for j in jobs:
        print(
            f"DEBUG FINAL job={j.id} "
            f"arrival={j.arrival_time} size={j.size} age={j.age} "
            f"remaining={j.remaining} start={j.start} end={j.end}"
        )

    print("\nAll tests passed.")