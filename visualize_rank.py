import matplotlib.pyplot as plt
from matplotlib.widgets import Button


def plot_rank_interactive(rank_data, snapshots):
    """
    Show an interactive plot with a 'Next' button to step through snapshots.

    Parameters
    ----------
    rank_data : list of (age_threshold, rank)
    snapshots : list of lists-of-ages, one per event
    """
    # --- build step-function arrays from rank_data ---
    finite_data = [(a, r) for a, r in rank_data if a != float('inf')]
    x_max = max(a for a, _ in finite_data) * 1.3 if finite_data else 15

    xs, ys = [], []
    for i, (a, r) in enumerate(finite_data):
        next_a = rank_data[i + 1][0] if i + 1 < len(rank_data) else x_max
        if next_a == float('inf'):
            next_a = x_max
        xs += [a, next_a]
        ys += [r, r]

    def rank_fn(age):
        current_rank = rank_data[0][1]
        for a, r in rank_data:
            if age >= a - 1e-6:
                current_rank = r
            else:
                break
        return current_rank

    # --- set up figure ---
    fig, ax = plt.subplots()
    plt.subplots_adjust(bottom=0.2)

    ax.step(xs, ys, where='post', color='steelblue', linewidth=2, label='rank function')
    scatter = ax.scatter([], [], color='tomato', zorder=5, s=60, label='jobs')
    title = ax.set_title('')
    ax.set_xlabel('Age')
    ax.set_ylabel('Rank')
    ax.legend()

    state = {'idx': 0}

    def draw(idx):
        ages = snapshots[idx]
        ranks = [rank_fn(a) for a in ages]
        scatter.set_offsets(list(zip(ages, ranks)))
        title.set_text(f'Event {idx + 1} / {len(snapshots)}')
        fig.canvas.draw_idle()

    draw(0)

    ax_btn = plt.axes([0.75, 0.05, 0.15, 0.075])
    btn = Button(ax_btn, 'Next')

    def on_next(_):
        if state['idx'] < len(snapshots) - 1:
            state['idx'] += 1
            draw(state['idx'])

    btn.on_clicked(on_next)
    plt.show()
