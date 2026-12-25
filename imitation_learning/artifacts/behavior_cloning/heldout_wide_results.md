# Frozen width-96 policy on held-out games

The frozen policy is a reasonable stochastic behavior-cloning seed for the quote/take and side/suit decision. On original test actions, sampling preserves the observed take frequency and its dependence on book state and time remaining. The hard rules shift the take frequency substantially. The replay evaluates a policy conditional on an observed action opportunity and pre-action state. Quote price, time until the next action, and the behavior of the policy in a closed-loop rollout require separate evaluation.

## Test setup

The fixed test split contains 477,867 original actions from 1,297 source games, including 43,717 takes. The evaluator reads only variant 0, uses the same feature construction and legality masks as validation, and checks that the checkpoint digest matches the saved validation rules. It applies the saved 0.22 marginal take-probability threshold and +0.5 take-logit offset as-is. Intervals are percentile intervals from 1,000 bootstrap resamples of whole source games. Each resample preserves the actions within each drawn game, and metrics are weighted by action rows.

## Action prediction

Conditional rows assess the side/suit distribution given the observed action kind. Macro average precision (AP) averages the one-vs-rest AP across the relevant classes.

| Prediction | Rows | NLL (95% CI) | Macro F1 (95% CI) | Macro AP | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint, 16 classes | 477,867 | 1.6944 [1.6910, 1.6978] | 0.2727 [0.2702, 0.2750] | 0.2901 | 29.03% |
| Quote side/suit | 434,150 | 1.5895 [1.5865, 1.5924] | 0.3013 [0.2994, 0.3029] | 0.3277 | 31.32% |
| Take side/suit | 43,717 | 0.4402 [0.4331, 0.4465] | 0.7866 [0.7825, 0.7913] | 0.9014 | 78.29% |
| Take side/suit with multiple legal slots | 40,934 | 0.4701 [0.4621, 0.4772] | 0.7718 [0.7672, 0.7768] | 0.8873 | 76.81% |

Binary take AP is 0.4247 at a 9.148% take prevalence. Take Brier score is 0.06484 [0.06431, 0.06538] and ten-bin take expected calibration error is 0.00135. The ten-bin top-label calibration error is 0.00742 for quote side/suit and 0.00720 for take side/suit. The highest-confidence bins are sparse. For example, the 0.8–0.9 take-probability bin contains 538 rows, with a mean predicted rate of 84.22% and an observed rate of 80.30%.

| Decision rule | Joint macro F1 (95% CI) | Joint accuracy | Take precision | Take recall | Take rate (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint argmax | 0.2727 [0.2702, 0.2750] | 29.03% | 42.55% | 29.43% | 6.327% [6.222%, 6.432%] |
| Take probability ≥ 0.22 | 0.2919 [0.2895, 0.2941] | 28.17% | 35.88% | 58.52% | 14.922% [14.743%, 15.108%] |
| Take-logit offset +0.5 | 0.2906 [0.2885, 0.2927] | 28.44% | 32.14% | 57.22% | 16.290% [16.101%, 16.490%] |

Sampling from the joint distribution gives an expected take rate of 9.260% [9.177%, 9.347%]. The observed rate is 9.148% [9.076%, 9.226%]. Resampling the two rates together gives a sampled excess of 0.111 percentage points [0.038, 0.177].

## Take rate by state

All rates are per observed decision. The time rows below restrict to decisions with at least one legal take. The machine-readable report also provides unfiltered time bins, book-slot counts, the fixed logit-offset rates, and game-bootstrap intervals for each rate.

| State | Decisions | Observed | Expected sampled | Joint argmax | Take probability ≥ 0.22 |
| --- | ---: | ---: | ---: | ---: | ---: |
| No legal take | 75,291 | 0.00% | 0.00% | 0.00% | 0.00% |
| One legal take | 85,248 | 3.26% | 3.42% | 1.61% | 2.44% |
| Two legal takes | 98,660 | 7.44% | 7.56% | 4.32% | 9.66% |
| Three or more legal takes | 218,668 | 15.36% | 15.49% | 11.25% | 27.30% |
| No two-sided suit | 195,792 | 3.70% | 3.77% | 1.86% | 4.12% |
| Minimum same-suit spread ≤ 1 | 52,559 | 23.57% | 23.71% | 18.24% | 45.40% |
| Minimum same-suit spread 2–5 | 125,533 | 13.22% | 13.38% | 9.88% | 22.82% |
| Minimum same-suit spread ≥ 6 | 103,983 | 7.21% | 7.32% | 4.43% | 10.33% |
| 0–14 s remaining, legal take | 36,002 | 15.96% | 16.22% | 14.15% | 28.99% |
| 15–29 s remaining, legal take | 33,545 | 15.52% | 15.24% | 13.09% | 27.20% |
| 30–59 s remaining, legal take | 60,801 | 12.65% | 13.35% | 9.79% | 22.93% |
| 60–119 s remaining, legal take | 103,130 | 10.34% | 10.24% | 6.90% | 16.43% |
| 120+ s remaining, legal take | 169,098 | 8.52% | 8.65% | 4.54% | 12.34% |

The largest absolute sampled error among the tested time bins with a legal take occurs at 30–59 seconds. The sampled policy is 0.70 percentage points high [0.46, 0.93]. The 0.22 threshold increases joint macro F1 by about 0.019 and selects takes at nearly twice the observed rate when the minimum spread is at most one.

## Reproduction

Run from the repository root. The script writes [heldout_wide.json](heldout_wide.json).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python \
  imitation_learning/experiments/evaluate_heldout.py \
  imitation_learning/artifacts/behavior_cloning/neural_wide_policy.pt \
  imitation_learning/artifacts/behavior_cloning/decision_wide.json \
  --output imitation_learning/artifacts/behavior_cloning/heldout_wide.json
```
