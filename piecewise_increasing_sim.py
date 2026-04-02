EPS = 1e-6


def apply_rank_func(rank_data, age):
    """Given rank_data and an age, return the corresponding rank."""
    current_rank = rank_data[0][1]
    for a, r in rank_data:
        if age >= a - EPS:
            current_rank = r
        else:
            break
    return current_rank


def rank_inv(age, target_rank, rank_data):
    """Given a current age and target rank, return the age at which the job reaches that rank."""
    if apply_rank_func(rank_data, age) >= target_rank:
        return age
    for a, r in rank_data:
        if a > age + EPS:
            if r >= target_rank:
                return a
    return float("inf")
