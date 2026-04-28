from dataclasses import dataclass

import numpy as np


EPS = 1e-9


@dataclass
class Job:
    id: int
    arrival_time: float
    size: float
    age: float = 0.0
    start: float | None = None
    end: float | None = None

    @property
    def remaining(self) -> float:
        return self.size - self.age


def process_data(path: str = "arrival_process_2.txt") -> list[Job]:
    data = np.loadtxt(path, delimiter=",")
    data = np.atleast_2d(data)

    jobs = [
        Job(id=i, arrival_time=float(arrival), size=float(size))
        for i, (arrival, size) in enumerate(data[:, :2])
    ]
    return sorted(jobs, key=lambda job: (job.arrival_time, job.id))


def normalize_rank_data(rank_data: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return sorted((float(age), float(rank)) for age, rank in rank_data)


def apply_rank_func(rank_data: list[tuple[float, float]], age: float) -> float:
    """
    Return the rank at exactly this age.

    This is intentionally not a step function. If the rank function is not
    explicitly defined at this age, the rank is 0.
    """
    for age_point, rank in rank_data:
        if abs(age_point - age) <= EPS:
            return rank
    return 0.0


def is_preemptable(rank_data: list[tuple[float, float]], age: float) -> bool:
    return any(abs(age_point - age) <= EPS for age_point, _ in rank_data)


def next_rank_age_at_or_after(rank_data: list[tuple[float, float]], age: float) -> float:
    for age_point, _ in rank_data:
        if age_point >= age - EPS:
            return age_point
    return float("inf")


def next_rank_passing_age(
    rank_data: list[tuple[float, float]],
    current_job: Job,
    jobs_present: list[Job],
) -> float:
    other_ranks = [
        apply_rank_func(rank_data, job.age)
        for job in jobs_present
        if job is not current_job
    ]

    if not other_ranks:
        return float("inf")

    rank_to_pass = min(other_ranks)
    for age_point, rank in rank_data:
        if age_point <= current_job.age + EPS:
            continue
        if rank >= rank_to_pass - EPS:
            return age_point

    return float("inf")


def add_arrivals_until(
    jobs: list[Job],
    arrival_counter: int,
    jobs_present: list[Job],
    current_time: float,
) -> int:
    while (
        arrival_counter < len(jobs)
        and jobs[arrival_counter].arrival_time <= current_time + EPS
    ):
        jobs_present.append(jobs[arrival_counter])
        arrival_counter += 1
    return arrival_counter


def choose_lowest_rank_job(
    rank_data: list[tuple[float, float]],
    jobs_present: list[Job],
) -> Job:
    return min(
        jobs_present,
        key=lambda job: (
            apply_rank_func(rank_data, job.age),
            job.arrival_time,
            job.id,
        ),
    )


def remove_completed_jobs(jobs_present: list[Job], current_time: float) -> None:
    for job in list(jobs_present):
        if job.remaining <= EPS:
            job.age = job.size
            job.end = current_time
            jobs_present.remove(job)


def run_rank_sim(rank_data: list[tuple[float, float]], input_path: str = "arrival_process_2.txt"):
    rank_data = normalize_rank_data(rank_data)
    jobs = process_data(input_path)

    current_time = 0.0
    arrival_counter = 0
    jobs_present: list[Job] = []
    current_job: Job | None = None

    while arrival_counter < len(jobs) or jobs_present:
        if arrival_counter % 100 == 0:
            print(arrival_counter)
        if not jobs_present:
            current_time = max(current_time, jobs[arrival_counter].arrival_time)
            arrival_counter = add_arrivals_until(
                jobs, arrival_counter, jobs_present, current_time
            )
            current_job = None

        remove_completed_jobs(jobs_present, current_time)
        if not jobs_present:
            continue

        if current_job not in jobs_present:
            current_job = choose_lowest_rank_job(rank_data, jobs_present)

        if current_job.start is None:
            current_job.start = current_time

        completion_time = current_time + current_job.remaining
        next_passing_age = next_rank_passing_age(rank_data, current_job, jobs_present)
        next_passing_time = current_time + (next_passing_age - current_job.age)
        next_arrival_time = (
            jobs[arrival_counter].arrival_time
            if arrival_counter < len(jobs)
            else float("inf")
        )

        if next_arrival_time < min(completion_time, next_passing_time) - EPS:
            age_at_arrival = current_job.age + (next_arrival_time - current_time)
            next_arrival_check_age = next_rank_age_at_or_after(rank_data, age_at_arrival)
            next_arrival_check_time = (
                current_time + (next_arrival_check_age - current_job.age)
            )
        else:
            next_arrival_check_time = float("inf")

        next_event_time = min(completion_time, next_passing_time, next_arrival_check_time)
        dt = next_event_time - current_time

        if dt < -EPS:
            raise RuntimeError("Next event time went backwards.")

        if dt <= EPS:
            current_time = next_event_time
        else:
            current_job.age += dt
            current_time = next_event_time

        arrival_counter = add_arrivals_until(
            jobs, arrival_counter, jobs_present, current_time
        )

        if current_job.remaining <= EPS:
            current_job.age = current_job.size
            current_job.end = current_time
            jobs_present.remove(current_job)
            current_job = None
            continue

        if is_preemptable(rank_data, current_job.age):
            best_job = choose_lowest_rank_job(rank_data, jobs_present)
            if best_job is not current_job:
                current_job = best_job

    job_delays = np.array([job.end - job.arrival_time for job in jobs])
    print(f"Mean delay: {np.mean(job_delays)}")
    print(job_delays)
    return job_delays, jobs


if __name__ == "__main__":
    rank_data = [(i / 32, i / 32) for i in range(300)]
    run_rank_sim(rank_data)