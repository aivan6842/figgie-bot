"""Live training metrics and a final PNG snapshot."""

import sys


class TrainingPlot:
    def __init__(self, path, show=True, *, title="PPO training", expected_profit=False, extra_panels=None):
        import matplotlib
        import matplotlib.pyplot as plt

        if not show:
            plt.switch_backend("Agg")
        self.plt = plt
        self.path = path
        self.figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        self.figure.suptitle(title)
        profit_lines = (
            ("mean_profit_update", "Rounds finished this update"),
            ("mean_profit_last_100_rounds", "Last 100 rounds"),
        )
        if expected_profit:
            profit_lines += (("mean_expected_last_100_rounds", "Expected, last 100 rounds"),)
        profit_title = "Training rollout profit" if expected_profit else "Profit (chips per round)"
        self.panels = ((axes[0, 0], profit_title, profit_lines),)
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
        self.updates = []
        self.series = {}
        for axis, title, metrics in self.panels:
            axis.set(title=title, xlabel="Update")
            axis.grid(alpha=0.25)
            for key, label in metrics:
                line, = axis.plot([], [], marker=".", label=label)
                self.series[key] = (line, [])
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
        self.updates.append(metrics["update"])
        for key, (line, values) in self.series.items():
            value = metrics[key]
            values.append(value if value is not None else float("nan"))
            line.set_data(self.updates, values)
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
