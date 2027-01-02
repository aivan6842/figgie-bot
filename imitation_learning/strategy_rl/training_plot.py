"""Live training metrics and a final PNG snapshot."""

from collections import deque
import sys


class TrainingPlot:
    def __init__(
        self, path, show=True, *, title="PPO training",
        extra_panels=None, diagnostic_panels=(),
    ):
        import matplotlib
        import matplotlib.pyplot as plt

        if not show:
            plt.switch_backend("Agg")
        self.plt = plt
        self.path = path
        rows = 2 + (len(diagnostic_panels) + 1) // 2
        self.figure, axes = plt.subplots(rows, 2, figsize=(11, 3.2 * rows), layout="constrained")
        self.figure.suptitle(title)
        self.profit_window = deque(maxlen=10)
        profit_lines = (
            ("mean_profit_update", "Rounds finished this update"),
            ("mean_profit_trend", "10-update average"),
        )
        self.panels = ((axes[0, 0], "Training profit (chips per round)", profit_lines),)
        axes[0, 0].set_ylabel("Chips per round")
        if extra_panels is None:
            extra_panels = (
                ("Policy loss", (("policy_loss", "Policy loss"),)),
                ("Value loss", (("value_loss", "Value loss"),)),
                ("Action entropy", (("entropy", "Entropy"),)),
            )
        self.panels += tuple(
            (axis, title, metrics)
            for axis, (title, metrics) in zip((axes[0, 1], axes[1, 0], axes[1, 1]), extra_panels)
        )
        for axis, panel in zip(axes[2:].flat, diagnostic_panels):
            title, metrics = panel
            self.panels += ((axis, title, metrics),)
        for axis in list(axes[2:].flat)[len(diagnostic_panels):]:
            axis.set_visible(False)
        self.series = {}
        for axis, title, metrics in self.panels:
            axis.set(title=title, xlabel="Update")
            axis.grid(alpha=0.25)
            for index, (key, label) in enumerate(metrics):
                style = {"marker": "."}
                if key == "mean_profit_update":
                    style.update(alpha=0.55, linewidth=1)
                elif key == "mean_profit_trend":
                    style = {"linewidth": 2.3, "marker": None}
                elif len(metrics) == 2 and index == 1:
                    # Leave the solid line and its dots visible at exact ties.
                    style = {"linestyle": "--", "marker": "o", "markerfacecolor": "none",
                             "markersize": 7, "markeredgewidth": 1.3}
                elif key == "validation_realized_gain":
                    axis.axhline(0, color="0.45", linestyle=":", linewidth=1)
                    axis.set_ylabel("Chips per round")
                line, = axis.plot([], [], label=label, **style)
                self.series[key] = (line, [], [])
            if len(metrics) > 1:
                axis.legend()
        self.show = show and self.figure.canvas.required_interactive_framework is not None
        if self.show:
            plt.show(block=False)
            self.figure.canvas.flush_events()
        elif show:
            print(f"Matplotlib backend {matplotlib.get_backend()} has no desktop window. "
                  f"Saving the plot to {path}.", file=sys.stderr)

    def record(self, metrics):
        if "mean_profit_update" in metrics:
            self.profit_window.append(metrics["mean_profit_update"])
            completed = [p for p in self.profit_window if p is not None]
            trend = sum(completed) / len(completed) if completed else None
            metrics = dict(metrics, mean_profit_trend=trend)
        for key, (line, updates, values) in self.series.items():
            if key not in metrics:
                continue
            value = metrics[key]
            updates.append(metrics["update"])
            values.append(value if value is not None else float("nan"))
            line.set_data(updates, values)
        for axis, _, _ in self.panels:
            axis.relim()
            axis.autoscale_view()
        if self.show and self.plt.fignum_exists(self.figure.number):
            self.figure.canvas.draw_idle()
            self.figure.canvas.flush_events()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.figure.savefig(self.path, dpi=150)
        self.plt.close(self.figure)
        print(f"Saved training plot to {self.path}", file=sys.stderr)
