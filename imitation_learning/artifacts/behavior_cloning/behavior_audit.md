# Frozen width-96 policy on logged validation states

The audit scores all 471,218 original validation actions across 3,882 actor-rounds. The recorded actor, pre-action state, action time and earlier event history are fixed. The checkpoint generates probabilities over 16 quote and take labels. A slot is a suit and a resting-quote side. An ask take buys from an ask.

| Marginal | Recorded | Sample mean | Central 95% of samples |
| --- | ---: | ---: | ---: |
| Take share | 9.21% | 9.34% | 9.27–9.41% |
| Ask among quotes | 42.22% | 42.12% | 42.01–42.24% |
| Ask among takes | 36.58% | 37.48% | 37.14–37.83% |
| Spades | 25.09% | 25.04% | 24.93–25.15% |
| Hearts | 24.87% | 24.90% | 24.79–25.02% |
| Clubs | 25.01% | 25.10% | 24.96–25.22% |
| Diamonds | 25.03% | 24.96% | 24.83–25.06% |

The main transition check anchors to the earlier recorded action of the same actor within the round. The model column sums the later action's probability of repeating the earlier suit, slot or label. For rows conditioned on two quotes or two takes, the earlier recorded action must have that kind. The denominator sums the later model's probability of that kind.

| Same-actor repetition | Recorded pairs | Recorded | Anchored model expectation |
| --- | ---: | ---: | ---: |
| Next action, same suit | 467,336 | 22.78% | 22.72% |
| Next action, same slot | 467,336 | 12.06% | 11.97% |
| Next action, same label | 467,336 | 10.76% | 10.67% |
| Next action, same slot given both quote | 382,954 | 13.06% | 12.96% |
| Next action, same slot given both take | 2,011 | 13.63% | 14.30% |
| Fourth subsequent action, same suit | 455,690 | 25.70% | 25.67% |
| Fourth subsequent action, same slot | 455,690 | 14.56% | 14.50% |
| Fourth subsequent action, same slot given both take | 4,242 | 14.29% | 13.09% |

As a secondary diagnostic, sampling both actions independently on their recorded states raises adjacent same-actor slot repetition to 17.69%, with a 17.58–17.81% central sample interval. When both sampled actions are takes, slot repetition rises to 59.27%, with a 58.27–60.27% sample interval. The second state still contains the consequences of the recorded actions. A hypothetical first sampled take can select a quote that remains in the later logged book because the corresponding real action left it there. The paired-sample rates describe the fixed-state procedure and cannot estimate repeated trades in a rollout.

The intervals summarize 64 draws over the fixed validation set. They capture sampling variability conditional on these states. Validation guided model selection. The anchored estimates support the checkpoint as a conditional action selector. A closed-loop test needs a state source that applies generated actions to inventory, cash and the book and supplies the resulting history for the next decision. The checkpoint supplies action type, side and suit. Concrete quote prices and action timing, including waiting or choosing which actor acts, need their own models or rules. The repository's browser harness tests the integration transport, and the strategy interface consumes market state. The repository documentation describes no implemented simulation model. [Experiment notes](../../experiments/README.md), [strategy and testing documentation](../../../docs/usage.md)

Run from the workspace root.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv/bin/python \
  imitation_learning/experiments/behavior_audit.py \
  --shards augmented_data/validation \
  --checkpoint imitation_learning/artifacts/behavior_cloning/neural_wide_policy.pt \
  --output imitation_learning/artifacts/behavior_cloning/behavior_audit.json
```

[Per-label and transition results](behavior_audit.json)
