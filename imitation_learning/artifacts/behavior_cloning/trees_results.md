# Suit-shared boosted trees

The two models use the same 40,129 original training actions from 110 complete rounds and evaluate all 471,218 original validation actions (43,418 takes). A stable seed-42 hash ranks the training rounds. Both runs use 100 boosting iterations per model, up to 31 leaves per tree, and four CPU threads. The scorer follows the 16-class action ordering in `transformer.ipynb`. The experiment uses the `train` and `validation` partitions only.

Each model uses a binary take gate and separate quote and take scorers shared across all candidate slots. The candidate scorers use bid/ask, candidate and partner holdings, candidate and related prices, current ownership and legality, and recent fill age and price. A softmax over candidate logits yields each conditional distribution. The take mask requires an opponent-owned quote and inventory or cash to execute. One legal take yields a deterministic take-slot prediction. The history variant adds round-to-date quote counts and ages, prior bid peaks, fills, net trade flow, inferred starting holdings, and the immediately preceding market action. History excludes the current row and resets at the round boundary.

| Model | Macro F1 | Joint NLL | Take AP | Quote accuracy | Quote NLL | Take accuracy | Take NLL | Elapsed | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Snapshot | 0.2271 | 1.8407 | 0.3074 | 0.2852 | 1.7052 | 0.7383 | 0.5718 | 36.90 s | 731 MiB |
| History | 0.2302 | 1.8008 | 0.3067 | 0.2996 | 1.6602 | 0.7366 | 0.5757 | 17.46 s | 926 MiB |

History reduced joint NLL by 0.0399 and raised quote-slot accuracy by 1.44 percentage points. Take AP and conditional take accuracy dipped slightly. A single legal take accounts for 6.64% of validation takes. The raw metrics include per-action F1. Elapsed times above include loading, fitting, and evaluation. The snapshot run had more disk I/O than the history run.

Commands from the repository root

```sh
/usr/bin/time -v .venv/bin/python imitation_learning/experiments/trees.py \
  --mode snapshot --train-rows 40000 --iterations 100 --threads 4 \
  --output imitation_learning/artifacts/behavior_cloning/trees_snapshot.json
/usr/bin/time -v .venv/bin/python imitation_learning/experiments/trees.py \
  --mode history --train-rows 40000 --iterations 100 --threads 4 \
  --output imitation_learning/artifacts/behavior_cloning/trees_history.json
```

The pilot used the history model with 15 iterations and a target of 10,000 train rows on the first three sorted validation shards. It checked input construction and evaluation on 10,344 train rows and 6,562 validation rows, using 568 MiB peak RSS and 3.81 seconds elapsed. Independent feature checks verified that changing the current action leaves features through that row identical and exchanging spades and clubs permutes the candidate features exactly.

## Posthoc quote-mask audit

The cash and inventory mask requires at least one chip to bid and one card of the specified suit to ask. The spread mask adds the requirement that, when both sides are present, the same-suit spread must exceed one chip to leave room for a price improvement. All 1,319,484 original training quotes and all 427,800 original validation quotes pass both masks. Their legality is established for the observed recordings.

The same fitted history model scored all three quote policies. The quote probabilities are renormalized over candidates admitted by the mask. If the spread mask removes every quote candidate and a take is available, the take gate receives all probability. The spread mask produced three such rows on validation. Both masks assigned nonzero probability to every recorded target.

| Quote candidates | Macro F1 | Joint NLL | Take AP | Quote accuracy | Quote NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| All eight | 0.23016 | 1.80078 | 0.30666 | 0.29956 | 1.66020 |
| Cash and inventory | 0.22938 | 1.79540 | 0.30666 | 0.29956 | 1.65426 |
| Cash, inventory and spread | 0.22935 | 1.79530 | 0.30681 | 0.29956 | 1.65416 |

The original history result reproduced exactly. The resource mask accounts for almost all of the improvement in joint NLL from masking. Both masked policies had slightly lower macro F1. The comparison took 19.58 seconds elapsed and peaked at 934 MiB RSS with three threads. The serialized model bundle was 1,098,713 bytes. For 256 validation rows with precomputed features, single-thread CPU scoring had a median of 2.21 ms and p95 of 2.53 ms.

```sh
/usr/bin/time -f 'elapsed %e s, peak RSS %M KiB' .venv/bin/python \
  imitation_learning/experiments/trees.py --mode history --train-rows 40000 \
  --iterations 100 --threads 3 --compare-quote-masks \
  --output imitation_learning/artifacts/behavior_cloning/trees_history_masks.json
```

## Larger take training sample

The larger take run preserves the exact quote sample and fits the gate and take slot on 160,286 original actions across 435 complete rounds. It increases the gate's binary training examples from 33,961 to 135,244 and the take scorer's legal candidate examples from 12,753 to 51,523.

| Quote candidates | Macro F1 | Joint NLL | Take AP | Quote accuracy | Quote NLL | Take accuracy | Take NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All eight | 0.23369 | 1.78984 | 0.32619 | 0.29956 | 1.66020 | 0.75508 | 0.51941 |
| Cash and inventory | 0.23287 | 1.78445 | 0.32619 | 0.29956 | 1.65426 | 0.75508 | 0.51941 |
| Cash, inventory and spread | 0.23285 | 1.78436 | 0.32635 | 0.29956 | 1.65416 | 0.75508 | 0.51941 |

With the same unmasked quote head, a fourfold increase in gate and take training rows improved take AP by 0.01953 and lowered take-slot NLL by 0.05629. Elapsed time was 24.16 seconds and peak RSS was 958 MiB. Serialized model size was 1,098,905 bytes, with median single-score latency of 2.22 ms and p95 of 2.47 ms on precomputed features.

```sh
/usr/bin/time -f 'elapsed %e s, peak RSS %M KiB' .venv/bin/python \
  imitation_learning/experiments/trees.py --mode history --train-rows 40000 \
  --gate-take-train-rows 160000 --iterations 100 --threads 3 --compare-quote-masks \
  --output imitation_learning/artifacts/behavior_cloning/trees_history_more_takes.json
```

## Scaling both samples

The largest tree run uses 1,000,376 original actions across 2,741 rounds for the gate and takes, including 843,298 gate examples and 322,667 legal take candidates. The quote head uses 160,286 original actions across 435 rounds and 1,165,440 quote candidates. It uses the same tree settings and full validation split as the smaller runs.

| Quote candidates | Macro F1 | Joint NLL | Take AP | Quote accuracy | Quote NLL | Take accuracy | Take NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All eight | 0.23648 | 1.76928 | 0.33764 | 0.30375 | 1.64204 | 0.75586 | 0.50570 |
| Cash and inventory | 0.23572 | 1.76541 | 0.33764 | 0.30375 | 1.63778 | 0.75586 | 0.50570 |
| Cash, inventory and spread | 0.23572 | 1.76535 | 0.33779 | 0.30375 | 1.63772 | 0.75586 | 0.50570 |

This produced the best unmasked joint macro F1 and lowest joint NLL of the tested tree checkpoints. The added resource and spread rules reduced joint NLL by another 0.00393. Elapsed time was 40.75 seconds and peak RSS was 1.84 GiB. The serialized bundle was 1,098,905 bytes. On one CPU thread, model scoring on precomputed features took a median of 2.34 ms and p95 of 2.87 ms.

```sh
/usr/bin/time -f 'elapsed %e s, peak RSS %M KiB' .venv/bin/python \
  imitation_learning/experiments/trees.py --mode history --train-rows 160000 \
  --gate-take-train-rows 1000000 --iterations 100 --threads 3 --compare-quote-masks \
  --output imitation_learning/artifacts/behavior_cloning/trees_history_scaled.json
```

## Quote-focused recent-history model

This run keeps the 1,000,376 original gate/take actions and enlarges the quote sample to 400,128 original actions from 1,097 rounds. It uses 170 iterations and up to 47 leaves per tree. The candidate inputs add the last quote price and price improvement in the slot, consecutive improvements, trailing 16-action quote and fill counts, the actor's previous slot, the change from eight recorded snapshots earlier, distance to the best same-side price, and paired-suit spread and fill comparisons. The current-action exclusion and spade/club permutation checks also passed for these features.

| Quote candidates | Macro F1 | Joint NLL | Take AP | Quote accuracy | Quote NLL | Take accuracy | Take NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All eight | 0.23864 | 1.74791 | 0.33892 | 0.30884 | 1.621725 | 0.76765 | 0.48347 |
| Cash and inventory | 0.23837 | 1.74611 | 0.33892 | 0.30884 | 1.619749 | 0.76765 | 0.48347 |
| Cash, inventory and spread | 0.23836 | 1.74610 | 0.33906 | 0.30884 | 1.619736 | 0.76765 | 0.48347 |

All variants assigned positive probability to every recorded target. The unmasked quote NLL is close to the historical Transformer’s displayed 1.6218, and the resource mask reduces it to 1.61975. The historical Transformer’s best saved joint NLL is 1.7327. The recent-history comparison bundles the sample increase, the new features, and the stronger boosting settings in one run. Elapsed time was 88.10 seconds and peak RSS was 3.78 GiB using four threads. The three tree ensembles occupy 2,759,611 serialized bytes. With precomputed features and one thread, median scoring latency was 3.39 ms and p95 was 3.49 ms.

```sh
/usr/bin/time -f 'elapsed %e s, peak RSS %M KiB' .venv/bin/python \
  imitation_learning/experiments/trees.py --mode recent --train-rows 400000 \
  --gate-take-train-rows 1000000 --iterations 170 --leaves 47 --threads 4 \
  --compare-quote-masks --output imitation_learning/artifacts/behavior_cloning/trees_recent.json
```

### Validation predictions and model export

The export repeats the quote-focused fit with the same seed and settings. The NPZ contains Unicode `game_id`, integer `round_id`, `seq_id`, and the notebook-ordered 16-class `target`, sorted by shard and then by game/round/sequence. It contains masked and unmasked quote distributions as `quote_probs` and `quote_probs_unmasked`, plus `take_probs`, `take_probability`, and `take_probability_unmasked`. The masked quote and gate values use the cash, inventory and spread policy. If the gate assigns zero probability to taking because no takes are legal, the conditional take row contains eight zeros. The pickle bundle stores the three fitted estimators, feature mode, slots, and class names for reuse with `trees.py`.

```sh
/usr/bin/time -f 'elapsed %e s, peak RSS %M KiB' .venv/bin/python \
  imitation_learning/experiments/trees.py --mode recent --train-rows 400000 \
  --gate-take-train-rows 1000000 --iterations 170 --leaves 47 --threads 4 \
  --compare-quote-masks \
  --validation-predictions imitation_learning/artifacts/behavior_cloning/trees_recent_validation.npz \
  --model-output imitation_learning/artifacts/behavior_cloning/trees_recent_model.pkl \
  --output imitation_learning/artifacts/behavior_cloning/trees_recent_export.json
```

The export rerun exactly reproduced the recorded recent-model metrics in 86.73 seconds elapsed, peaking at 3.80 GiB RSS. All 471,218 validation keys were unique and matched their dataset targets. The exported distributions normalized correctly, and reloading the 2,760,075-byte model bundle reproduced the exported predictions for the first validation shard. The compressed predictions occupy 35,212,364 bytes.
