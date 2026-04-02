"""
Snapshot visualizer for the discrete-rank queueing simulation.

Plots a rank function curve with circles representing jobs at given ages.
Provides a simple interface to pass in new age snapshots and step through them.

Usage:
    from snapshot_visualizer import SnapshotVisualizer

    rank_function = [(0, 1.0), (5, 2.0), (10, 3.5), ...]  # (age, rank) tuples
    ages_0 = [1.0, 3.5, 7.2]        # initial job ages
    ages_1 = [2.0, 4.5, 0.0, 8.2]   # next snapshot

    viz = SnapshotVisualizer(rank_function, ages_0)
    viz.add_snapshot(ages_1)
    viz.show()          # opens window; click "Next Snapshot" to advance
"""

from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rank_at_age(rank_function: list[tuple[float, float]], age: float) -> float:
    """Interpolate the rank at a given age from the rank function."""
    if age <= rank_function[0][0]:
        return rank_function[0][1]
    for i in range(1, len(rank_function)):
        if age <= rank_function[i][0] + 1e-9:
            a0, r0 = rank_function[i - 1]
            a1, r1 = rank_function[i]
            if np.isclose(a0, a1):
                return r1
            t = (age - a0) / (a1 - a0)
            return r0 + t * (r1 - r0)
    return rank_function[-1][1]


# ── Main class ────────────────────────────────────────────────────────────────

class SnapshotVisualizer:
    """
    Visualizes a rank function with job-age snapshots.

    Parameters
    ----------
    rank_function : list of (age, rank) tuples
        The piecewise-linear rank function.
    initial_ages : list of float
        Ages of jobs in the first snapshot.
    """

    def __init__(self, rank_function: list[tuple[float, float]],
                 initial_ages: list[float]):
        self.rank_function = rank_function
        self._snapshots: list[list[float]] = [list(initial_ages)]
        self._event_labels: list[str] = ["Initial state"]
        self._current_idx = 0

    # -- public API ----------------------------------------------------------

    def add_snapshot(self, ages: list[float], event_label: str = ""):
        """Queue another snapshot of job ages to display."""
        self._snapshots.append(list(ages))
        self._event_labels.append(event_label)

    def show(self):
        """Open the interactive matplotlib window."""
        self._build_figure()
        self._draw_snapshot()
        plt.show()

    # -- internals -----------------------------------------------------------

    def _build_figure(self):
        ages_curve = [a for a, _ in self.rank_function]
        ranks_curve = [r for _, r in self.rank_function]

        self._fig, self._ax = plt.subplots(figsize=(12, 6))
        plt.subplots_adjust(bottom=0.2)

        # Rank function curve
        self._ax.plot(ages_curve, ranks_curve, color="#4a90d9",
                      linewidth=1.5, alpha=0.6, label="Rank function")
        self._ax.set_xlabel("Age", fontsize=12)
        self._ax.set_ylabel("Rank", fontsize=12)
        self._ax.set_title("Rank Function — Snapshot Viewer", fontsize=14)
        self._ax.grid(True, alpha=0.2)

        # Scatter layer for job circles
        self._scatter = self._ax.scatter(
            [], [], s=100, c="#3498db", edgecolors="white",
            linewidth=1.5, zorder=5, label="Jobs")

        self._annotations: list = []

        # Info text box
        self._info_text = self._ax.text(
            0.02, 0.98, "", transform=self._ax.transAxes, fontsize=10,
            verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                      alpha=0.9))

        self._ax.legend(loc="upper right", fontsize=9)

        # "Next Snapshot" button
        ax_btn = plt.axes([0.4, 0.05, 0.2, 0.06])
        self._btn = Button(ax_btn, "Next Snapshot",
                           color="#ecf0f1", hovercolor="#bdc3c7")
        self._btn.on_clicked(self._on_next)

    def _draw_snapshot(self):
        ax = self._ax

        # Clear old annotations
        for ann in self._annotations:
            ann.remove()
        self._annotations.clear()

        ages = self._snapshots[self._current_idx]
        ranks = [_rank_at_age(self.rank_function, a) for a in ages]

        # Handle overlapping circles
        age_counts = Counter(round(a, 2) for a in ages)
        for age_val, count in age_counts.items():
            if count > 1:
                r = _rank_at_age(self.rank_function, age_val)
                ann = ax.annotate(
                    f"×{count}", (age_val, r),
                    textcoords="offset points", xytext=(8, 8),
                    fontsize=9, fontweight="bold", color="#e74c3c", zorder=7)
                self._annotations.append(ann)

        # Jitter overlapping ranks slightly so circles don't hide each other
        jittered_ranks = list(ranks)
        age_seen: dict[float, int] = {}
        for i, a in enumerate(ages):
            key = round(a, 2)
            if key in age_seen:
                age_seen[key] += 1
                jittered_ranks[i] += age_seen[key] * 0.15
            else:
                age_seen[key] = 0

        self._scatter.set_offsets(
            list(zip(ages, jittered_ranks)) if ages else np.empty((0, 2)))

        # Auto-zoom x-axis
        if ages:
            max_age = max(ages)
            ax.set_xlim(-0.5, max(max_age + 2, 5))
        else:
            ax.set_xlim(-0.5, 5)

        # Info text
        label = self._event_labels[self._current_idx]
        event_line = f"Event: {label}\n" if label else ""
        self._info_text.set_text(
            f"Snapshot: {self._current_idx + 1} / {len(self._snapshots)}\n"
            f"{event_line}"
            f"Jobs: {len(ages)}")

        self._fig.canvas.draw_idle()

    def _on_next(self, event):
        if self._current_idx + 1 < len(self._snapshots):
            self._current_idx += 1
            self._draw_snapshot()
        else:
            self._info_text.set_text(
                self._info_text.get_text() + "\n\n*** NO MORE SNAPSHOTS ***")
            self._fig.canvas.draw_idle()


# ── Quick demo ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Example: use the project's own rank data for a quick sanity check
    from inputs import get_rank_data

    rank_fn = get_rank_data(max_age=300)

    snap0 = [0.5, 3.0, 7.0, 12.0]
    snap1 = [1.5, 4.0, 0.0, 8.0, 13.0]
    snap2 = [2.5, 5.0, 1.0, 9.0]

    viz = SnapshotVisualizer(rank_fn, snap0)
    viz.add_snapshot(snap1)
    viz.add_snapshot(snap2)
    viz.show()