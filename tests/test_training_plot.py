from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from imitation_learning.strategy_rl.training_plot import TrainingPlot


class TrainingPlotTests(TestCase):
    def test_rolling_profit_and_overlapping_validation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "plot.png"
            plot = TrainingPlot(path, show=False, diagnostic_panels=(
                ("Validation", (("validation_policy_profit", "PPO"),
                                ("validation_maker_profit", "Maker"))),
                ("Gain", (("validation_realized_gain", "Gain"),)),
            ))
            for update in range(1, 12):
                metrics = dict(update=update, mean_profit_update=update,
                               mean_profit_last_100_rounds=update)
                if update in (5, 10):
                    metrics.update(validation_policy_profit=3, validation_maker_profit=3,
                                   validation_realized_gain=0)
                plot.record(metrics)
            self.assertEqual(plot.series["mean_profit_trend"][2][-1], 6.5)
            policy, steps, values = plot.series["validation_policy_profit"]
            maker, _, baseline = plot.series["validation_maker_profit"]
            self.assertEqual(steps, [5, 10])
            self.assertEqual(values, baseline)
            self.assertNotEqual(policy.get_linestyle(), maker.get_linestyle())
            self.assertEqual(maker.get_markerfacecolor(), "none")
            self.assertEqual(plot.series["validation_realized_gain"][2], [0, 0])
            plot.save()
            self.assertTrue(path.stat().st_size)
