import random
import piecewise_increasing_sim
import job_queue
from snapshot_visualizer import SnapshotVisualizer
EPS = 1e-6

def total_time_to_rank(rank, rank_data, jobs):
    """Total time for all jobs to reach rank, summed across jobs. When there MAY BE completions"""
    total = 0
    completed = []
    for job in jobs:
        if job.size - job.age <= EPS:  # already complete, skip
            continue
        time_needed = piecewise_increasing_sim.rank_inv(job.age, rank, rank_data) - job.age
        time_to_complete = job.size - job.age
        if time_to_complete <= time_needed:
            total += time_to_complete
            completed.append((job, time_to_complete))
        else:
            total += time_needed
    return total, completed

def rank_inv_completion(job, target_rank, rank_data):
    """Returns age when job reaches target_rank, or None if job completes first."""
    remaining = job.size - job.age
    age = job.age
    if piecewise_increasing_sim.apply_rank_func(rank_data, age) >= target_rank:
        return age
    candidates = [(a, r) for (a, r) in rank_data if a > age]
    for (a, r) in candidates:
        # job completes before reaching this breakpoint
        if a - age >= remaining:
            return None
        if r >= target_rank - 1e-10:
            return a
    return None

def advance_lowest_jobs(remaining, jobs, rank_data, result_ages, t_now, completed):
    """
    Returns (result_ages, remaining, t_now, completed).
    Stops after the first completion so the caller can loop and handle each
    completion separately.
    """
    while remaining > EPS:
        current_min_rank = float('inf')
        lowest_jobs = []

        for i, (job, age) in enumerate(zip(jobs, result_ages)):
            if job.size - age <= EPS:
                continue

            rank = piecewise_increasing_sim.apply_rank_func(rank_data, age)

            if rank < current_min_rank - EPS:
                current_min_rank = rank
                lowest_jobs = [(i, job, age, rank)]
            elif abs(rank - current_min_rank) <= EPS:
                lowest_jobs.append((i, job, age, rank))

        if not lowest_jobs:
            break

        lowest_jobs.sort(key=lambda x: x[1].arrival_time)
        i, job, age, rank = lowest_jobs[0]

        next_age = None
        for (a, r) in rank_data:
            if a > age + EPS:
                next_age = a
                break
        if next_age is None:
            dt = min(job.size - age, remaining)
        else:
            dt = min(job.size - age, next_age - age, remaining)

        result_ages[i] += dt
        remaining -= dt
        t_now += dt

        if result_ages[i] >= job.size - EPS:
            result_ages[i] = job.size
            completed.append((job, t_now))
            return result_ages, remaining, t_now, completed  # stop at first completion

    return result_ages, remaining, t_now, completed


# handles bisections
def find_rank_after_time(T, old_rank_data, jobs, snapshot, t_now=0.0):
    active_jobs = [j for j in jobs if j.size - j.age > EPS]
    if not active_jobs:
        return 0, [j.age for j in jobs], [], t_now

    min_rank = min(piecewise_increasing_sim.apply_rank_func(old_rank_data, job.age)
                for job in active_jobs)
    max_age = max(old_rank_data, key=lambda x: x[0])[0]
    max_rank = max(old_rank_data, key=lambda x: x[1])[1]

    rank_data = old_rank_data.copy()
    rank_data.append((max_age+1,max_rank+1))

    all_ranks = sorted(set(r
        for (a, r) in rank_data))
    completed = []

    # already at max rank, just advance lowest jobs with full T
    if not all_ranks:
        result_ages = [job.age for job in jobs]

        result_ages, _, t_now, completed = advance_lowest_jobs(
            T, jobs, rank_data, result_ages, t_now, completed
        )
        snapshot.add_snapshot(result_ages.copy())

        return min_rank, result_ages, completed, t_now

    # Search for target rank
    lo, hi = 0, len(all_ranks) - 1
    while hi - lo > 1:
        mid = (lo + hi + 1) // 2
        t, completions = total_time_to_rank(all_ranks[mid], rank_data, jobs)

        if t > T:
            hi = mid
        elif completions:
            # completion_hi = mid #new eent
            hi = mid   # but also mark special mode
        else:
            lo = mid 
        # simulation to rank all_ranks[lo] - no completions here
    target_rank = all_ranks[lo]
    # Closest rank to T here there are NO completions
    closest_time, completed = total_time_to_rank(target_rank, rank_data, jobs)

    t_now+=closest_time
    
    result_ages = [
        job.size if (age := rank_inv_completion(job, target_rank, rank_data)) is None
        else age
        for job in jobs
    ]    

    snapshot.add_snapshot(result_ages.copy())

    remaining = T - closest_time

    if remaining > EPS:
        result_ages, _, t_now, completed = advance_lowest_jobs(
            remaining, jobs, rank_data, result_ages, t_now, completed
        )
        snapshot.add_snapshot(result_ages.copy())

    return target_rank, result_ages, completed, t_now

def sim_arrival(n, rank_data, total_time, mean_interarrival, mean_size):

    snapshot_visualizer = SnapshotVisualizer(rank_data, [])

    time_passed = 0.0
    current_jobs = []
    all_jobs = []
    jobs_generated = 0
    job_id = 1

    # schedule the first arrival
    next_arrival_time = random.expovariate(1.0 / mean_interarrival)

    while True:
        if time_passed >= total_time - EPS:
            break

        # boundary is the sooner of: next arrival or total_time
        next_arrival = next_arrival_time if jobs_generated < n else float("inf")
        boundary = min(total_time, next_arrival)

        if current_jobs and time_passed < boundary - EPS:
            budget = boundary - time_passed
            _, result_ages, completed, t_now = find_rank_after_time(
                budget, rank_data, current_jobs, snapshot_visualizer, time_passed
            )

            # update ages
            for i, j in enumerate(current_jobs):
                if j.end > 0:
                    continue
                j.age = result_ages[i]

            # record completions
            for job_obj, t_finish in completed:
                if job_obj.end == 0:
                    job_obj.end = t_finish
                    # print(f"job {job_obj.id} completed at t={job_obj.end:.4f}")

            if completed:
                snapshot_visualizer.add_snapshot([j.age for j in current_jobs])

            if t_now <= time_passed + EPS:
                break  # no progress made
            time_passed = t_now

            # drop completed jobs
            current_jobs = [j for j in current_jobs if j.size - j.age > EPS]

            if completed:
                continue  # loop back: more completions may follow before boundary

        else:
            # no active jobs or already at boundary — jump forward
            if time_passed < boundary - EPS:
                time_passed = boundary

        # at boundary: generate and admit the next job if one is due
        if jobs_generated < n and next_arrival_time <= time_passed + EPS:
            size = random.expovariate(1.0 / mean_size)
            job = job_queue.Job(
                id=job_id,
                arrival_time=time_passed,
                size=size,
                age=0,
                remaining=size,
                start=0,
                end=0,
            )
            current_jobs.append(job)
            all_jobs.append(job)
            jobs_generated += 1
            job_id += 1
            # print(f"admitted job {job.id} (size={size:.3f}) at t={time_passed:.4f}")

            # schedule the next arrival randomly
            if jobs_generated < n:
                next_arrival_time = time_passed + random.expovariate(1.0 / mean_interarrival)
            else:
                next_arrival_time = float("inf")

        snapshot_visualizer.add_snapshot([j.age for j in current_jobs])

        if not current_jobs and jobs_generated >= n:
            break

    return all_jobs, snapshot_visualizer

rank_data = [
    (0.0, 3.359),
    (0.1, 3.478),
    (0.2, 3.605),
    (0.3, 3.739),
    (0.4, 3.879),
    (0.5, 4.024),
    (0.6, 4.173),
    (0.7, 4.326),
    (0.8, 4.481),
    (0.9, 4.637),
    (1.0, 4.794),
    (1.1, 4.950),
    (1.2, 5.104),
    (1.3, 5.255),
    (1.4, 5.401),
    (1.5, 5.543),
    (1.6, 5.679),
    (1.7, 5.808),
    (1.8, 5.929),
    (1.9, 6.041),
    (2.0, 6.144),
    (2.1, 6.237),
    (2.2, 6.319),
    (2.3, 6.391),
    (2.4, 6.451),
    (2.5, 6.500),
    (2.6, 6.537),
    (2.7, 6.563),
    (2.8, 6.578),
    (2.9, 6.582),
    (3.0, 6.576),
    (3.1, 6.560),
    (3.2, 6.534),
    (3.3, 6.501),
    (3.4, 6.460),
    (3.5, 6.413),
    (3.6, 6.360),
    (3.7, 6.302),
    (3.8, 6.240),
    (3.9, 6.176),
    (4.0, 6.110),
    (4.1, 6.043),
    (4.2, 5.975),
    (4.3, 5.907),
    (4.4, 5.840),
    (4.5, 5.773),
    (4.6, 5.707),
    (4.7, 5.642),
    (4.8, 5.577),
    (4.9, 5.512),
    (5.0, 5.447),
    (5.1, 5.381),
    (5.2, 5.314),
    (5.3, 5.244),
    (5.4, 5.172),
    (5.5, 5.096),
    (5.6, 5.016),
    (5.7, 4.932),
    (5.8, 4.843),
    (5.9, 4.749),
    (6.0, 4.651),
    (6.1, 4.547),
    (6.2, 4.439),
    (6.3, 4.327),
    (6.4, 4.211),
    (6.5, 4.093),
    (6.6, 3.973),
    (6.7, 3.853),
    (6.8, 3.733),
    (6.9, 3.614),
    (7.0, 3.498),
    (7.1, 3.385),
    (7.2, 3.276),
    (7.3, 3.172),
    (7.4, 3.074),
    (7.5, 2.982),
    (7.6, 2.897),
    (7.7, 2.817),
    (7.8, 2.744),
    (7.9, 2.677),
    (8.0, 2.615),
    (8.1, 2.558),
    (8.2, 2.505),
    (8.3, 2.456),
    (8.4, 2.408),
    (8.5, 4.062),
    (8.6, 4.015),
    (8.7, 3.968),
    (8.8, 3.918),
    (8.9, 3.866),
    (9.0, 3.809),
    (9.1, 3.747),
    (9.2, 3.680),
    (9.3, 3.606),
    (9.4, 3.525),
    (9.5, 3.436),
    (9.6, 3.340),
    (9.7, 3.236),
    (9.8, 3.125),
    (9.9, 3.006),
    (10.0, 2.879),
    (10.1, 2.746),
    (10.2, 2.606),
    (10.3, 2.461),
    (10.4, 2.312),
    (10.5, 2.158),
    (10.6, 2.002),
    (10.7, 1.845),
    (10.8, 1.687),
    (10.9, 1.530),
    (11.0, 1.375),
    (11.1, 1.225),
    (11.2, 1.079),
    (11.3, 0.939),
    (11.4, 0.808),
    (11.5, 0.685),
    (11.6, 0.573),
    (11.7, 0.473),
    (11.8, 0.385),
    (11.9, 0.312),
    (12.0, 0.253),
    (12.1, 0.210),
    (12.2, 0.184),
    (12.3, 0.175),
    (12.4, 0.184),
    (12.5, 0.211),
    (12.6, 0.256),
    (12.7, 0.320),
    (12.8, 0.402),
    (12.9, 0.503),
    (13.0, 0.621),
    (13.1, 0.757),
    (13.2, 0.909),
    (13.3, 1.078),
    (13.4, 1.261),
    (13.5, 1.459),
    (13.6, 1.670),
    (13.7, 1.892),
    (13.8, 2.126),
    (13.9, 2.368),
    (14.0, 2.619),
    (14.1, 2.876),
    (14.2, 3.139),
    (14.3, 3.405),
    (14.4, 3.673),
    (14.5, 3.942),
    (14.6, 4.210),
    (14.7, 4.476),
    (14.8, 4.739),
    (14.9, 4.998),
    (15.0, 5.250),
    (15.1, 5.496),
    (15.2, 5.733),
    (15.3, 5.962),
    (15.4, 6.180),
    (15.5, 6.388),
    (15.6, 6.584),
    (15.7, 6.768),
    (15.8, 6.940),
    (15.9, 7.099),
    (16.0, 5.045),
    (16.1, 5.178),
    (16.2, 5.297),
    (16.3, 5.403),
    (16.4, 5.495),
    (16.5, 5.575),
    (16.6, 5.642),
    (16.7, 5.697),
    (16.8, 5.740),
    (16.9, 5.772),
    (17.0, 5.793),
    (17.1, 5.804),
    (17.2, 5.807),
    (17.3, 5.800),
    (17.4, 5.786),
    (17.5, 5.766),
    (17.6, 5.739),
    (17.7, 5.707),
    (17.8, 5.671),
    (17.9, 5.632),
    (18.0, 5.590),
    (18.1, 5.547),
    (18.2, 5.503),
    (18.3, 5.459),
    (18.4, 5.416),
    (18.5, 5.374),
    (18.6, 5.333),
    (18.7, 5.296),
    (18.8, 5.262),
    (18.9, 5.231),
    (19.0, 5.204),
    (19.1, 5.181),
    (19.2, 5.162),
    (19.3, 5.149),
    (19.4, 5.139),
    (19.5, 5.134),
    (19.6, 5.134),
    (19.7, 5.138),
    (19.8, 5.146),
    (19.9, 5.157),
    (20.0, 5.172),
    (20.1, 5.189),
    (20.2, 5.209),
    (20.3, 5.231),
    (20.4, 5.253),
    (20.5, 5.277),
    (20.6, 5.299),
    (20.7, 5.321),
    (20.8, 5.341),
    (20.9, 5.359),
    (21.0, 5.373),
    (21.1, 5.384),
    (21.2, 5.389),
    (21.3, 5.390),
    (21.4, 5.384),
    (21.5, 5.371),
    (21.6, 5.351),
    (21.7, 5.324),
    (21.8, 5.287),
    (21.9, 5.242),
    (22.0, 5.188),
    (22.1, 5.124),
    (22.2, 5.051),
    (22.3, 4.967),
    (22.4, 4.874),
    (22.5, 4.771),
    (22.6, 4.658),
    (22.7, 4.536),
    (22.8, 4.404),
    (22.9, 4.264),
    (23.0, 4.115),
    (23.1, 3.959),
    (23.2, 3.796),
    (23.3, 3.626),
    (23.4, 3.450),
    (23.5, 3.270),
    (23.6, 3.086),
    (23.7, 2.899),
    (23.8, 2.710),
    (23.9, 2.520),
    (24.0, 5.131),
    (24.1, 4.943),
    (24.2, 4.757),
    (24.3, 4.574),
    (24.4, 4.396),
    (24.5, 4.224),
    (24.6, 4.058),
    (24.7, 3.899),
    (24.8, 3.748),
    (24.9, 3.607),
    (25.0, 3.474),
    (25.1, 3.352),
    (25.2, 3.240),
    (25.3, 3.138),
    (25.4, 3.046),
    (25.5, 2.965),
    (25.6, 2.894),
    (25.7, 2.833),
    (25.8, 2.780),
    (25.9, 2.737),
    (26.0, 2.700),
    (26.1, 2.671),
    (26.2, 2.648),
    (26.3, 2.631),
    (26.4, 2.619),
    (26.5, 2.611),
    (26.6, 2.609),
    (26.7, 2.611),
    (26.8, 2.619),
    (26.9, 2.634),
    (27.0, 2.655),
    (27.1, 2.686),
    (27.2, 2.727),
    (27.3, 2.780),
    (27.4, 2.846),
    (27.5, 2.928),
    (27.6, 3.026),
    (27.7, 3.143),
    (27.8, 3.278),
    (27.9, 3.433),
    (28.0, 3.606),
    (28.1, 3.797),
    (28.2, 4.005),
    (28.3, 4.227),
    (28.4, 4.461),
    (28.5, 4.705),
    (28.6, 4.954),
    (28.7, 5.207),
    (28.8, 5.458),
    (28.9, 5.705),
    (29.0, 5.945),
    (29.1, 6.173),
    (29.2, 6.389),
    (29.3, 6.589),
    (29.4, 6.771),
    (29.5, 6.936),
    (29.6, 7.080),
    (29.7, 7.205),
    (29.8, 7.311),
    (29.9, 7.397),
    (30.0, 7.465),
    (30.1, 7.516),
    (30.2, 7.551),
    (30.3, 7.571),
    (30.4, 7.579),
    (30.5, 7.576),
    (30.6, 7.563),
    (30.7, 7.543),
    (30.8, 7.516),
    (30.9, 7.485),
    (31.0, 7.452),
    (31.1, 7.417),
    (31.2, 7.382),
    (31.3, 7.349),
    (31.4, 7.319),
    (31.5, 5.393),
    (31.6, 5.372),
    (31.7, 5.358),
    (31.8, 5.350),
    (31.9, 5.350),
    (32.0, 5.358),
    (32.1, 5.376),
    (32.2, 5.403),
    (32.3, 5.439),
    (32.4, 5.485),
    (32.5, 5.540),
    (32.6, 5.605),
    (32.7, 5.679),
    (32.8, 5.761),
    (32.9, 5.851),
    (33.0, 5.948),
    (33.1, 6.052),
    (33.2, 6.161),
    (33.3, 6.274),
    (33.4, 6.389),
    (33.5, 6.507),
    (33.6, 6.625),
    (33.7, 6.741),
    (33.8, 6.855),
    (33.9, 6.965),
    (34.0, 7.070),
    (34.1, 7.169),
    (34.2, 7.259),
    (34.3, 7.340),
    (34.4, 7.411),
    (34.5, 7.471),
    (34.6, 7.518),
    (34.7, 7.552),
    (34.8, 7.572),
    (34.9, 7.578),
    (35.0, 7.568),
    (35.1, 7.544),
    (35.2, 7.503),
    (35.3, 7.448),
    (35.4, 7.377),
    (35.5, 7.290),
    (35.6, 7.189),
    (35.7, 7.073),
    (35.8, 6.944),
    (35.9, 6.801),
    (36.0, 6.645),
    (36.1, 6.477),
    (36.2, 6.299),
    (36.3, 6.110),
    (36.4, 5.912),
    (36.5, 5.706),
    (36.6, 5.493),
    (36.7, 5.274),
    (36.8, 5.049),
    (36.9, 4.821),
    (37.0, 4.591),
    (37.1, 4.358),
    (37.2, 4.125),
    (37.3, 3.892),
    (37.4, 3.662),
    (37.5, 3.434),
    (37.6, 3.209),
    (37.7, 2.990),
    (37.8, 2.776),
    (37.9, 2.570),
    (38.0, 2.371),
    (38.1, 2.181),
    (38.2, 2.000),
    (38.3, 1.830),
    (38.4, 1.670),
    (38.5, 1.523),
    (38.6, 1.388),
    (38.7, 1.265),
    (38.8, 1.156),
    (38.9, 1.061),
    (39.0, 0.979),
    (39.1, 0.912),
    (39.2, 0.859),
    (39.3, 0.820),
    (39.4, 0.795),
    (39.5, 0.784),
    (39.6, 0.787),
    (39.7, 0.803),
    (39.8, 0.833),
    (39.9, 0.874),
    (40.0, 0.927),
]

# jobs = [
#     job_queue.Job(id=1, arrival_time=0.000, size=5.091, age=0, remaining=5.091, start=0, end=0),
#     job_queue.Job(id=2, arrival_time=4.101, size=3.789, age=0, remaining=3.789, start=0, end=0),
#     job_queue.Job(id=3, arrival_time=6.375, size=1.669, age=0, remaining=1.669, start=0, end=0),
#     job_queue.Job(id=4, arrival_time=9.955, size=7.808, age=0, remaining=7.808, start=0, end=0),
#     job_queue.Job(id=5, arrival_time=10.782, size=6.434, age=0, remaining=6.434, start=0, end=0),
#     job_queue.Job(id=6, arrival_time=24.316, size=1.195, age=0, remaining=1.195, start=0, end=0),
#     job_queue.Job(id=7, arrival_time=24.355, size=2.537, age=0, remaining=2.537, start=0, end=0),
#     job_queue.Job(id=8, arrival_time=35.592, size=4.019, age=0, remaining=4.019, start=0, end=0),
#     job_queue.Job(id=9, arrival_time=37.893, size=4.017, age=0, remaining=4.017, start=0, end=0),
#     job_queue.Job(id=10, arrival_time=39.095, size=0.289, age=0, remaining=0.289, start=0, end=0),
#     job_queue.Job(id=11, arrival_time=41.260, size=18.512, age=0, remaining=18.512, start=0, end=0),
#     job_queue.Job(id=12, arrival_time=42.509, size=0.015, age=0, remaining=0.015, start=0, end=0),
#     job_queue.Job(id=13, arrival_time=46.108, size=4.918, age=0, remaining=4.918, start=0, end=0),
#     job_queue.Job(id=14, arrival_time=50.402, size=4.494, age=0, remaining=4.494, start=0, end=0),
#     job_queue.Job(id=15, arrival_time=57.939, size=0.996, age=0, remaining=0.996, start=0, end=0),
#     job_queue.Job(id=16, arrival_time=58.828, size=2.376, age=0, remaining=2.376, start=0, end=0),
#     job_queue.Job(id=17, arrival_time=71.406, size=1.304, age=0, remaining=1.304, start=0, end=0),
#     job_queue.Job(id=18, arrival_time=74.350, size=0.057, age=0, remaining=0.057, start=0, end=0),
#     job_queue.Job(id=19, arrival_time=75.743, size=2.825, age=0, remaining=2.825, start=0, end=0),
#     job_queue.Job(id=20, arrival_time=79.278, size=4.198, age=0, remaining=4.198, start=0, end=0),
#     job_queue.Job(id=21, arrival_time=79.578, size=4.021, age=0, remaining=4.021, start=0, end=0),
#     job_queue.Job(id=22, arrival_time=79.818, size=15.609, age=0, remaining=15.609, start=0, end=0),
#     job_queue.Job(id=23, arrival_time=84.712, size=0.590, age=0, remaining=0.590, start=0, end=0),
#     job_queue.Job(id=24, arrival_time=87.804, size=0.667, age=0, remaining=0.667, start=0, end=0),
#     job_queue.Job(id=25, arrival_time=96.588, size=2.044, age=0, remaining=2.044, start=0, end=0),
#     job_queue.Job(id=26, arrival_time=98.488, size=0.745, age=0, remaining=0.745, start=0, end=0),
#     job_queue.Job(id=27, arrival_time=100.574, size=1.933, age=0, remaining=1.933, start=0, end=0),
#     job_queue.Job(id=28, arrival_time=105.297, size=9.775, age=0, remaining=9.775, start=0, end=0),
#     job_queue.Job(id=29, arrival_time=107.403, size=4.698, age=0, remaining=4.698, start=0, end=0),
#     job_queue.Job(id=30, arrival_time=107.492, size=2.094, age=0, remaining=2.094, start=0, end=0),
#     job_queue.Job(id=31, arrival_time=108.665, size=2.618, age=0, remaining=2.618, start=0, end=0),
#     job_queue.Job(id=32, arrival_time=112.722, size=20.473, age=0, remaining=20.473, start=0, end=0),
#     job_queue.Job(id=33, arrival_time=115.261, size=1.913, age=0, remaining=1.913, start=0, end=0),
#     job_queue.Job(id=34, arrival_time=120.847, size=3.958, age=0, remaining=3.958, start=0, end=0),
#     job_queue.Job(id=35, arrival_time=120.880, size=6.584, age=0, remaining=6.584, start=0, end=0),
#     job_queue.Job(id=36, arrival_time=124.495, size=4.367, age=0, remaining=4.367, start=0, end=0),
#     job_queue.Job(id=37, arrival_time=125.497, size=4.240, age=0, remaining=4.240, start=0, end=0),
#     job_queue.Job(id=38, arrival_time=126.919, size=5.779, age=0, remaining=5.779, start=0, end=0),
#     job_queue.Job(id=39, arrival_time=139.219, size=0.873, age=0, remaining=0.873, start=0, end=0),
#     job_queue.Job(id=40, arrival_time=144.836, size=2.120, age=0, remaining=2.120, start=0, end=0),
#     job_queue.Job(id=41, arrival_time=160.018, size=4.795, age=0, remaining=4.795, start=0, end=0),
#     job_queue.Job(id=42, arrival_time=167.011, size=2.371, age=0, remaining=2.371, start=0, end=0),
#     job_queue.Job(id=43, arrival_time=175.983, size=7.733, age=0, remaining=7.733, start=0, end=0),
#     job_queue.Job(id=44, arrival_time=176.562, size=0.387, age=0, remaining=0.387, start=0, end=0),
#     job_queue.Job(id=45, arrival_time=177.773, size=1.917, age=0, remaining=1.917, start=0, end=0),
#     job_queue.Job(id=46, arrival_time=178.728, size=1.210, age=0, remaining=1.210, start=0, end=0),
#     job_queue.Job(id=47, arrival_time=183.321, size=3.767, age=0, remaining=3.767, start=0, end=0),
#     job_queue.Job(id=48, arrival_time=188.214, size=1.676, age=0, remaining=1.676, start=0, end=0),
#     job_queue.Job(id=49, arrival_time=188.723, size=12.639, age=0, remaining=12.639, start=0, end=0),
#     job_queue.Job(id=50, arrival_time=190.258, size=3.147, age=0, remaining=3.147, start=0, end=0),
#     job_queue.Job(id=51, arrival_time=194.530, size=9.373, age=0, remaining=9.373, start=0, end=0),
#     job_queue.Job(id=52, arrival_time=194.804, size=5.926, age=0, remaining=5.926, start=0, end=0),
#     job_queue.Job(id=53, arrival_time=195.197, size=4.033, age=0, remaining=4.033, start=0, end=0),
#     job_queue.Job(id=54, arrival_time=198.683, size=4.249, age=0, remaining=4.249, start=0, end=0),
#     job_queue.Job(id=55, arrival_time=206.179, size=2.076, age=0, remaining=2.076, start=0, end=0),
#     job_queue.Job(id=56, arrival_time=216.964, size=1.134, age=0, remaining=1.134, start=0, end=0),
#     job_queue.Job(id=57, arrival_time=219.789, size=0.920, age=0, remaining=0.920, start=0, end=0),
#     job_queue.Job(id=58, arrival_time=225.013, size=0.398, age=0, remaining=0.398, start=0, end=0),
#     job_queue.Job(id=59, arrival_time=228.067, size=8.091, age=0, remaining=8.091, start=0, end=0),
#     job_queue.Job(id=60, arrival_time=231.815, size=2.221, age=0, remaining=2.221, start=0, end=0),
#     job_queue.Job(id=61, arrival_time=232.395, size=1.058, age=0, remaining=1.058, start=0, end=0),
#     job_queue.Job(id=62, arrival_time=242.375, size=4.629, age=0, remaining=4.629, start=0, end=0),
#     job_queue.Job(id=63, arrival_time=245.912, size=1.916, age=0, remaining=1.916, start=0, end=0),
#     job_queue.Job(id=64, arrival_time=249.413, size=3.222, age=0, remaining=3.222, start=0, end=0),
#     job_queue.Job(id=65, arrival_time=249.518, size=8.617, age=0, remaining=8.617, start=0, end=0),
#     job_queue.Job(id=66, arrival_time=253.858, size=0.799, age=0, remaining=0.799, start=0, end=0),
#     job_queue.Job(id=67, arrival_time=258.106, size=3.088, age=0, remaining=3.088, start=0, end=0),
#     job_queue.Job(id=68, arrival_time=262.362, size=0.347, age=0, remaining=0.347, start=0, end=0),
#     job_queue.Job(id=69, arrival_time=264.638, size=1.437, age=0, remaining=1.437, start=0, end=0),
#     job_queue.Job(id=70, arrival_time=270.092, size=2.207, age=0, remaining=2.207, start=0, end=0),
#     job_queue.Job(id=71, arrival_time=276.387, size=0.958, age=0, remaining=0.958, start=0, end=0),
#     job_queue.Job(id=72, arrival_time=278.987, size=0.041, age=0, remaining=0.041, start=0, end=0),
#     job_queue.Job(id=73, arrival_time=280.392, size=1.198, age=0, remaining=1.198, start=0, end=0),
#     job_queue.Job(id=74, arrival_time=287.191, size=6.122, age=0, remaining=6.122, start=0, end=0),
#     job_queue.Job(id=75, arrival_time=289.882, size=4.520, age=0, remaining=4.520, start=0, end=0),
#     job_queue.Job(id=76, arrival_time=292.885, size=1.929, age=0, remaining=1.929, start=0, end=0),
#     job_queue.Job(id=77, arrival_time=293.330, size=0.734, age=0, remaining=0.734, start=0, end=0),
#     job_queue.Job(id=78, arrival_time=294.311, size=7.712, age=0, remaining=7.712, start=0, end=0),
#     job_queue.Job(id=79, arrival_time=302.501, size=4.760, age=0, remaining=4.760, start=0, end=0),
#     job_queue.Job(id=80, arrival_time=305.412, size=13.763, age=0, remaining=13.763, start=0, end=0),
#     job_queue.Job(id=81, arrival_time=305.511, size=1.642, age=0, remaining=1.642, start=0, end=0),
#     job_queue.Job(id=82, arrival_time=310.818, size=7.616, age=0, remaining=7.616, start=0, end=0),
#     job_queue.Job(id=83, arrival_time=312.784, size=0.187, age=0, remaining=0.187, start=0, end=0),
#     job_queue.Job(id=84, arrival_time=324.592, size=0.149, age=0, remaining=0.149, start=0, end=0),
#     job_queue.Job(id=85, arrival_time=327.962, size=0.096, age=0, remaining=0.096, start=0, end=0),
#     job_queue.Job(id=86, arrival_time=331.868, size=0.188, age=0, remaining=0.188, start=0, end=0),
#     job_queue.Job(id=87, arrival_time=333.604, size=1.554, age=0, remaining=1.554, start=0, end=0),
#     job_queue.Job(id=88, arrival_time=333.682, size=0.213, age=0, remaining=0.213, start=0, end=0),
#     job_queue.Job(id=89, arrival_time=355.217, size=5.423, age=0, remaining=5.423, start=0, end=0),
#     job_queue.Job(id=90, arrival_time=357.094, size=0.112, age=0, remaining=0.112, start=0, end=0),
#     job_queue.Job(id=91, arrival_time=365.372, size=1.741, age=0, remaining=1.741, start=0, end=0),
#     job_queue.Job(id=92, arrival_time=365.961, size=0.740, age=0, remaining=0.740, start=0, end=0),
#     job_queue.Job(id=93, arrival_time=376.928, size=2.943, age=0, remaining=2.943, start=0, end=0),
#     job_queue.Job(id=94, arrival_time=376.986, size=0.099, age=0, remaining=0.099, start=0, end=0),
#     job_queue.Job(id=95, arrival_time=380.419, size=1.927, age=0, remaining=1.927, start=0, end=0),
#     job_queue.Job(id=96, arrival_time=380.786, size=10.110, age=0, remaining=10.110, start=0, end=0),
#     job_queue.Job(id=97, arrival_time=381.530, size=3.922, age=0, remaining=3.922, start=0, end=0),
#     job_queue.Job(id=98, arrival_time=387.895, size=1.298, age=0, remaining=1.298, start=0, end=0),
#     job_queue.Job(id=99, arrival_time=398.494, size=5.598, age=0, remaining=5.598, start=0, end=0),
#     job_queue.Job(id=100, arrival_time=401.207, size=2.466, age=0, remaining=2.466, start=0, end=0),
# ]
N               = 100000     # number of jobs to generate
MEAN_INTERARRIVAL = 5.0  # mean time between arrivals
MEAN_SIZE         = 3.0  # mean job size
T               = 10000

jobs, viz = sim_arrival(N, rank_data, T, MEAN_INTERARRIVAL, MEAN_SIZE)

completed = [j for j in jobs if j.end > 0 and j.size - j.age <= EPS]
if completed:
    delays = [j.end - j.arrival_time for j in completed]
    print(f"Completed jobs: {len(completed)} / {len(jobs)}")
    print(f"Mean delay: {sum(delays) / len(delays):.4f}")
else:
    print("No jobs completed.")

viz.show()
