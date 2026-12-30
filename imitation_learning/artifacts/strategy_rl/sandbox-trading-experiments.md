# Sandbox trading experiments

Each policy faced the same frozen imitation checkpoint and started on the same seeds as its comparator. The expected metric averages the terminal payout over the four possible target suits while preserving the trades actually executed and cash paid. Realized profit uses the drawn target. Differences are paired by seed and intervals are approximate 95% confidence intervals.

| Experiment | Seeds | Outcome | Results |
| --- | --- | --- | --- |
| Take price margins of 1, 2 and 4 | 72000–72063 | Margin 2 led the margin sweep at +2.31 expected chips versus inventory, paired CI [-0.68, 5.30]. | [Pilot](trade-thresholds-pilot.json) |
| Margin 2 confirmation | 73000–73255 | Margin 2 gained +0.13 expected chips versus inventory, paired CI [-1.21, 1.47]. | [Confirmation](trade-thresholds-confirmation.json) |
| Posted-ask and sale holding bounds | 74000–74127 | Conditioning the inventory estimates on public evidence of prior ownership gained -0.23 expected chips versus inventory, paired CI [-1.09, 0.63]. | [Quote bounds](trade-quote-bounds.json) |
| Learned policy holdout | 75000–75511 | Learned +3.54 expected and -1.37 realized. Inventory +3.29 expected and -2.63 realized. Paired expected difference +0.25, CI [-0.40, 0.89]. | [Holdout](trade-policy-holdout.json) |
| Passive quoting pilot | 76000–76095 | The 0.5-chip quote margin gained +10.29 expected chips versus inventory, paired CI [8.19, 12.39]. The realized paired gain was +11.45, CI [2.77, 20.13]. | [Maker pilot](trade-maker-pilot.json) |
| Passive quoting confirmation | 77000–77255 | The 0.5-chip quote margin averaged +17.85 realized and +14.23 expected. The paired gains versus inventory were +9.73 realized, CI [5.19, 14.28], and +9.78 expected, CI [8.49, 11.07]. | [Maker confirmation](trade-maker-confirmation.json) |

The passive quoting policy takes the inventory policy's favorable orders and otherwise attempts one quote. It starts at a 4-chip bid or 10-chip ask on an empty side and improves a competing quote by one chip when that leaves an estimated margin. Estimated edge uses the learner's hand and public trades, averaging over which opponent might fill the quote. The experiment places quotes through the sandbox book and runs the usual opponents and settlement.

Run the experiments from the repository root.

```bash
uv run python -m imitation_learning.experiments.sandbox_trade_thresholds --rounds 64 --seed 72000
uv run python -m imitation_learning.experiments.sandbox_trade_thresholds --rounds 256 --seed 73000 --margins 2
uv run python -m imitation_learning.experiments.sandbox_trade_thresholds --rounds 128 --seed 74000 --margins 2 --quote-bounds
uv run python -m imitation_learning.experiments.sandbox_trade_thresholds --rounds 512 --seed 75000 --margins
uv run python -m imitation_learning.experiments.sandbox_trade_thresholds --rounds 96 --seed 76000 --margins --maker
uv run python -m imitation_learning.experiments.sandbox_trade_thresholds --rounds 256 --seed 77000 --margins --maker
```
