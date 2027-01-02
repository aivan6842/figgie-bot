# Experiment log

The numbered sections follow the order in which the project first tried each approach. Related reruns are grouped together. Detailed metrics and reproduction commands follow the timeline.

## 01 Live strategy baselines

The [threshold bot](../../strategies/simple.py) established a baseline. A [Bayesian strategy](../../strategies/bayesian_strat.py) estimated trade value under hidden deck configurations, and an [LLM strategy](../../strategies/agentic.py) tested structured decisions. These strategies established the live interface and had no comparable profit benchmark.

## 02 Action prediction and more data

The snapshot [GBDT](GBDT.ipynb) and [MLP](MLP.ipynb) reached roughly .24 and .218 macro F1 on their respective splits. MLP iterations explored class weighting and regularization. The [Transformer](transformer.ipynb) added book and fill histories, then factorized take versus quote and the side/suit decision. [Additional recordings and symmetry augmentation](../data_collection/README.md) expanded training while preserving original games for evaluation. The [learning curve](transformer_learning_curve.py) improved joint NLL from 1.775 at 1,000 source rounds to 1.741 at 2,000. Full data reached 1.733 at its lowest saved NLL.

## 03 Goal-suit prediction

A separate target was tested with [GBDT](goal_suit_gbdt.ipynb), [MLP](goal_suit_mlp.ipynb) and [Transformer](goal_suit_transformer.ipynb) notebooks. The later [feature ablation](#goal-suit-prediction) measured 33.0% early-round and 87.6% late-round accuracy using hand and market history.

## 04 Opponent model selection and audit

[Quote priors](#conditional-quote-frequency-baseline), [suit-shared trees](#suit-shared-tree-experiments), and [masked neural models](#shared-suit-neural-policy) tested feature history and legal action masks. [Take thresholds](#deterministic-action-diagnostics) improved F1 while overpredicting takes. [Tree blends](#tree-and-neural-quote-ensemble) added scoring cost for a modest F1 gain. The standalone width-96 neural scorer had the lowest validation NLL and became the frozen simulator opponent. On 477,867 original test actions it reached .273 joint macro F1 and 78.3% conditional take side/suit accuracy. [Held-out results](../artifacts/behavior_cloning/heldout_wide_results.md) · [Behavior audit](../artifacts/behavior_cloning/behavior_audit.md)

## 05 Take-only strategy learning

[PPO](../strategy_rl/train.py) compared terminal realized, target-averaged, and dense expected rewards. The [counterfactual trainer](../strategy_rl/profit_train.py) learned trade values relative to passing and tested short opponent-response rollouts. Holdout gains over the inventory heuristic were inconclusive. Wider trade margins and quote-derived holdings bounds gave similarly inconclusive gains. [Training guide](../README.md#train-and-evaluate-the-strategy) · [Paired trading experiments](../artifacts/strategy_rl/sandbox-trading-experiments.md)

## 06 Passive quoting and pricing

A [passive quoting heuristic](#sandbox-passive-quoting) beat take-only inventory by +9.73 realized chips per round on 256 paired seeds. The [quote-price diagnostic](#quote-price-diagnostic) found the largest errors on empty book sides. A fitted model for those prices provided a second regime for [stress tests](sandbox_quote_price_stress.py). A parameter sweep retained the original passive quote settings. [Fitting results](../artifacts/strategy_rl/maker-training-86000.json)

## 07 Maker PPO

[Maker PPO](../../strategies/maker_policy.py) learned to adjust the heuristic across pass, take, and legal quote actions. I tested the original [1,000-update checkpoint](../artifacts/strategy_rl/maker-ppo-1000.pt) in live play. These results predate the corrected deal and payout. An earlier checkpoint at 150 updates averaged +25.38 realized chips per round with default opponent prices and +20.12 with fitted prices. The paired gains over the heuristic were +14.39 and +13.89 chips per round, respectively, with both approximate 95% intervals above zero. The comparison used the same 256 starting scenarios under each pricing rule. The second rule used recorded quotes to set the first bid or ask on an empty side of the market. [Holdout data](../artifacts/strategy_rl/maker-ppo-holdout.json) · [250-update training curve](../artifacts/strategy_rl/maker-ppo-250-training.png) · [1,000-update training curve](../artifacts/strategy_rl/maker-ppo-1000-training.png)

## Behavior cloning benchmark summary

The width-96 neural policy with detailed history had the lowest joint validation NLL among the models and ensembles tested, at 1.69981, with hard argmax macro F1 .26865. It sampled an expected 9.34% takes on validation, close to the recorded 9.21%, and scored a prepared single decision in 93.65 μs median on one CPU thread. The 50/50 tree quote blend with this policy improved hard macro F1 to .27543 in the paired evaluation and increased NLL to 1.70082 while requiring both scorers. The deterministic take-rule diagnostic improved F1 at the cost of a higher take rate. [Selected neural checkpoint](../artifacts/behavior_cloning/neural_wide_policy.pt)

| Probability comparison | Joint NLL | Joint macro F1 | Median/p95 CPU scorer |
| --- | ---: | ---: | ---: |
| Width-96 neural with detailed history | 1.69981 | .26865 | 93.65/104.08 μs |
| Width-96 neural, 50/50 projected tree quote blend | 1.70082 | .27543 | Both scorers required |
| Width-48 neural, 50/50 projected tree quote blend | 1.72375 | .27018 | Both scorers required |
| Width-96 neural, basic history control | 1.73238 | .26192 | 95.5/109.5 μs |
| Archived full-data Transformer, lowest saved NLL | 1.73270 | .25070 | Unmeasured |
| Recent-history tree, resource and spread mask | 1.74610 | .23836 | 3.39/3.49 ms |
| Width-48 history neural | 1.74641 | .25978 | 84.4/94.9 μs |

CPU measurements time single-row scoring from precomputed features on one thread. The cost of maintaining or computing history and converting simulated state into model inputs is outside these timings. The models predict type and slot for recorded action rows. A simulator still needs action timing, quote price generation, live-state legality and closed-loop validation. Validation scores guide the experiment choices. The later held-out audit assesses the frozen policy on recorded states. Strategy profit is measured separately in the sandbox.

The main entry points are the [neural trainer and checkpoint loader](neural.py), [tree trainer and prediction exporter](trees.py), [quote frequency baseline](quote_baseline.py), [deterministic decision analysis](decision_thresholds.py) and [hybrid probability analysis](decision_hybrid.py). The [width-48 checkpoint](../artifacts/behavior_cloning/neural_policy.pt) and [recent-history tree model bundle](../artifacts/behavior_cloning/trees_recent_model.pkl) also reproduce the paired comparisons.

## Evaluation

Use the fixed `augmented_data/train` and `augmented_data/validation` splits and choose configurations on validation. Fit statistics, priors, normalization and model weights using training rows only. Original and augmented versions of each source game stay together. Training can use variants 0–7. Evaluate every original validation action and keep the test split untouched during development.

| Dataset | Actions | Quote | Take |
| --- | ---: | ---: | ---: |
| Original train (variant 0) | 1,452,916 | 1,319,484 | 133,432 |
| Each synthetic train variant (1–7) | 1,452,916 | 1,319,484 | 133,432 |
| All train variants | 11,623,328 | 10,555,872 | 1,067,456 |
| Validation (variant 0 only) | 471,218 | 427,800 | 43,418 |

The original train and validation rows contain 3,972 and 1,294 distinct source rounds across 206 and 203 Parquet shards, respectively. A streamed audit found zero shared train/validation source games, zero source rounds split across shards, and no duplicate sequence IDs within a source round.

The target is one of 16 action type, side and suit triples. Use the resting quote's side for take labels. There is no wait label in these data. Evaluate joint macro F1 over all 16 labels with zero for undefined scores, and micro-averaged joint NLL in natural log units. Use the same model checkpoint for both values. A factorized model computes the joint distribution as the product of the type probability and the side/suit probability given that type. Measure quote and take side/suit NLL and accuracy separately, each conditioned on the recorded action type. Report take average precision when available.

Build features from the decision-time state and strictly earlier events in the same game variant and round. The legacy take mask requires a resting quote from another seat and a card to sell into a bid or enough cash to buy from an ask. Count recorded actions excluded by each legality mask and report those counts alongside scores. For takes, also report the fraction with exactly one legal choice. Compare single-decision latency on the intended CPU deployment path, with model loading outside the benchmark. Include median and p95 and state whether feature preparation is timed. Report data variant policy, training rows, seed, elapsed time, model size, and evaluation rows with each checkpoint.

## Historical validation benchmarks

| Model | Train rows | Epoch | Joint NLL | Joint macro F1 | Quote NLL | Quote accuracy | Take NLL | Take accuracy | Take AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer, 1,000 source rounds | 2,920,024 | 6 | 1.7749 | .2442 | 1.6608 | .2910 | .4922 | .7647 | .3870 |
| Transformer, 2,000 source rounds | 5,860,456 | 6 | 1.7413 | .2594 | 1.6285 | .2981 | .4780 | .7708 | .4006 |
| Transformer, full training, best saved macro F1 | 11,623,328 | 4 | 1.7376 | .2623 | 1.6261 | .2990 | .4749 | .7696 | .4036 |
| Transformer, full training, lowest saved joint NLL | 11,623,328 | 5 | 1.7327 | .2507 | 1.6218 | .3001 | .4697 | .7741 | .4058 |

The [Transformer notebook](transformer.ipynb) contains the saved full-data run. The historical subset results are recorded above. The 1,000/2,000-round rows were selected by quote NLL. Best macro F1 at 1,000 rounds was .2554 at epoch 5. The full-data notebook has five saved epochs and was configured for ten, at batch size 5,000. The learning curves used batch size 1,024. The notebook has 693,237 parameters, a 3-layer Transformer over 16 earlier book snapshots, 8 earlier fills and the current state, and a conditional quote price head. The saved single-legal-take rate is about 6.64%. The older [MLP](MLP.ipynb) and [GBDT](GBDT.ipynb) use `formatted_data` and their own splits. Their saved macro F1 values are .2176 and .24 respectively. The MLP reports NLL 1.8956. These historical benchmarks use different data from the fixed augmented validation split.

The original learning curve invocation is recorded below for provenance. It executes the notebook's split cell, which materializes test rows as well as training and validation. Use the new train/validation-only entry points for model selection.

```bash
uv run python imitation_learning/experiments/transformer_learning_curve.py \
  --rounds 1000 2000 --epochs 6 --batch-size 1024 \
  --output imitation_learning/artifacts/behavior_cloning/transformer_learning_curve_reproduction
```

## Initial resource snapshot

On 2026-12-24 the machine exposed an AMD Ryzen 5 5600X with six cores and twelve logical CPUs. Available RAM was about 1.5–1.7 GiB out of 30 GiB, with 8 GiB swap occupied. CUDA was unavailable inside the sandbox. Outside the sandbox, PyTorch 2.16.0+cu132 successfully ran a CUDA matrix multiplication on the RTX 3070. Of 8 GiB nominal VRAM, about 1.9 GiB was free before creating a new process context and 1.35 GiB after. Three existing Python processes held GPU allocations. Four sleeping Python processes with a common VS Code parent accounted for about 21 GiB of RSS. GPU utilization was 0% at the time of the check. The workspace volume had 799 GiB available. Streaming or disk-backed arrays and one training run at a time fit this snapshot better than loading full Parquet splits into pandas. Start CPU trials at 2–4 threads and zero data-loader workers. Check the current memory budget before larger runs.

The later resource check showed about 20 GiB of available RAM and 5.8 GiB of free swap. The larger neural and tree jobs used this later memory budget.

## Conditional quote frequency baseline

`quote_baseline.py` asks which one of eight slots is chosen on a recorded quote action. The uniform policy assigns equal probability to bids when the actor can afford a one-chip bid and to asks when the actor holds a card of that suit. For the empirical policy, a candidate's context combines its side, held count capped at four, both resting price buckets for that suit and whether the actor owns the resting quote for that candidate. The policy estimates the fraction of eligible exposures selected in each context with a Beta(1, 1) prior and normalizes the eight scores over eligible slots.

| Policy | Validation quote NLL | Validation quote accuracy |
| --- | ---: | ---: |
| Uniform eligible | 1.915654 | .145175 |
| Empirical context | 1.789497 | .263198 |

Accuracy uses the first argmax in the script's slot order, including for uniform-policy ties. The scan found zero recorded quote slots excluded by the resource mask, zero invalid recorded quote prices and zero rows with no eligible slots across 10,555,872 training and 427,800 validation quote rows. These are conditional metrics for the eight quote classes. The single-threaded scan completed in 30.62 seconds with a peak RSS of 154,996 KiB.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python \
  imitation_learning/experiments/quote_baseline.py --data-dir augmented_data
```

## Suit-shared tree experiments

The trees use a take gate and conditional candidate scorers with shared suit features. The history configuration summarizes only prior events and adds earlier quote and fill activity to the current snapshot. All rows below use the same 471,218-action validation split. The label-order-independent scores are shown with their quote/take conditional breakdown.

| Configuration | Quote training rows | Gate and take training rows | Joint NLL | Macro F1 | Quote NLL | Quote acc. | Take NLL | Take acc. | Take AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Snapshot | 40,129 | 40,129 | 1.84072 | .22706 | 1.70520 | .28517 | .57177 | .73827 | .30739 |
| History | 40,129 | 40,129 | 1.80078 | .23016 | 1.66020 | .29956 | .57570 | .73661 | .30666 |
| History, resource mask | 40,129 | 40,129 | 1.79540 | .22938 | 1.65426 | .29956 | .57570 | .73661 | .30666 |
| History, resource and spread mask | 40,129 | 40,129 | 1.79530 | .22935 | 1.65416 | .29956 | .57570 | .73661 | .30681 |
| History, more take data | 40,129 | 160,286 | 1.78984 | .23369 | 1.66020 | .29956 | .51941 | .75508 | .32619 |
| History, more take data, resource mask | 40,129 | 160,286 | 1.78445 | .23287 | 1.65426 | .29956 | .51941 | .75508 | .32619 |
| History, more take data, resource and spread mask | 40,129 | 160,286 | 1.78436 | .23285 | 1.65416 | .29956 | .51941 | .75508 | .32635 |
| History, scaled quote and take data | 160,286 | 1,000,376 | 1.76928 | .23648 | 1.64204 | .30375 | .50570 | .75586 | .33764 |
| History, scaled data, resource mask | 160,286 | 1,000,376 | 1.76541 | .23572 | 1.63778 | .30375 | .50570 | .75586 | .33764 |
| History, scaled data, resource and spread mask | 160,286 | 1,000,376 | 1.76535 | .23572 | 1.63772 | .30375 | .50570 | .75586 | .33779 |
| Recent history, expanded quote training | 400,128 | 1,000,376 | 1.74791 | .23864 | 1.62173 | .30884 | .48347 | .76765 | .33892 |
| Recent history, expanded quote training, resource mask | 400,128 | 1,000,376 | 1.74611 | .23837 | 1.61975 | .30884 | .48347 | .76765 | .33892 |
| Recent history, expanded quote training, resource and spread mask | 400,128 | 1,000,376 | 1.74610 | .23836 | 1.61974 | .30884 | .48347 | .76765 | .33906 |

Quote masks were applied after fitting. The resource mask requires cash for a bid and inventory for an ask. The tree spread mask additionally requires room to improve when both resting sides exist. All validation targets received nonzero probability. Three validation rows had no remaining quote slot under the combined mask, and the model assigned their mass to take. The scaled run took 39.64 seconds in the runner, including preparation and validation. The serialized bundle was 1.10 MB. On one CPU thread, median single-decision scoring was 2.34 ms and p95 was 2.87 ms over 256 decisions with precomputed features. The table reports source rows before constructing binary candidate examples. [Detailed tree notes](../artifacts/behavior_cloning/trees_results.md) · [Scaled tree metrics](../artifacts/behavior_cloning/trees_history_scaled.json)

The recent-history tree used 170 iterations and up to 47 leaves per tree, with recent counts and prices added to the history features. It completed in 88.10 seconds, peaked at 3.78 GiB RSS, and serialized to 2.76 MB. Precomputed-feature CPU median and p95 scoring were 3.39 ms and 3.49 ms. [Recent-history metrics](../artifacts/behavior_cloning/trees_recent.json)

```bash
uv run python imitation_learning/experiments/trees.py --mode history \
  --train-rows 160000 --gate-take-train-rows 1000000 --iterations 100 \
  --threads 3 --compare-quote-masks --output imitation_learning/artifacts/behavior_cloning/trees_history_scaled.json
uv run python imitation_learning/experiments/trees.py --mode recent \
  --train-rows 400000 --gate-take-train-rows 1000000 --iterations 170 --leaves 47 \
  --threads 4 --compare-quote-masks --output imitation_learning/artifacts/behavior_cloning/trees_recent.json
```

## Shared-suit neural policy

The shared neural scorer evaluates each suit using its own features, the same-color partner, and pooled features from the four suits. The history features are causal summaries of quotes and fills earlier in the round. Joint softmax applies masks before sampling, with take probability equal to the sum of the eight take slots. Neural runs use 1,452,916 original training actions and the same full validation split. The validation mask audit found zero excluded targets, and 6.64% of recorded takes had only one available take slot.

| Configuration | Epoch | Joint NLL | Macro F1 | Quote NLL | Quote acc. | Take NLL | Take acc. | Take AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Take mask only | 2 | 1.83629 | .24940 | 1.71308 | .28492 | .57705 | .73739 | .37071 |
| Resource quote mask | 2 | 1.82351 | .24880 | 1.70534 | .28565 | .54483 | .74584 | .37816 |
| Resource and spread quote mask | 2 | 1.82125 | .24852 | 1.70215 | .28673 | .54985 | .74391 | .37859 |
| Relative prices, paired suits and spread mask | 2 | 1.82422 | .24265 | 1.70209 | .28616 | .56599 | .73822 | .37117 |
| History, relative prices, paired suits and spread mask | 2 | 1.80783 | .24776 | 1.68854 | .28864 | .54439 | .74365 | .38432 |
| History five-epoch run, best macro F1 | 4 | 1.78284 | .26007 | 1.66988 | .29145 | .50259 | .75886 | .39932 |
| History five-epoch run, best NLL | 5 | 1.77956 | .24971 | 1.66961 | .29260 | .49212 | .76231 | .40088 |
| History with 16-epoch cosine schedule, best macro F1 | 11 | 1.75332 | .26636 | 1.64607 | .29561 | .47060 | .77106 | .41187 |
| History with 16-epoch cosine schedule, best NLL | 16 | 1.74641 | .25978 | 1.64084 | .29699 | .46138 | .77401 | .41585 |
| Width 96, detailed history, 16-epoch cosine schedule, best macro F1 | 11 | 1.71645 | .27524 | 1.60872 | .30657 | .45923 | .77565 | .41920 |
| Width 96, detailed history, 16-epoch cosine schedule, best NLL | 16 | 1.69981 | .26865 | 1.59383 | .31110 | .44483 | .78117 | .42370 |
| Width 96, basic history control, 16-epoch cosine schedule, best NLL | 16 | 1.73238 | .26192 | 1.62694 | .30032 | .45436 | .77696 | .41816 |

The tree spread mask removes both quote slots when a two-sided book has no interior price. The neural spread mask additionally excludes asks when the resting ask is one chip. The five-epoch history run took 104.76 seconds on the RTX 3070. Its CPU single-decision scoring with precomputed features took 80.0 μs median and 89.5 μs p95 across 2,048 measurements on one thread. [Detailed neural notes and commands](../artifacts/behavior_cloning/neural_results.md)

The selected width-96 detailed-history checkpoint scored 93.65 μs median and 104.08 μs p95 with precomputed features. [Selected neural checkpoint](../artifacts/behavior_cloning/neural_wide_policy.pt)

The matched width-96 basic-history control used the same original training actions, optimizer settings, masks, seed, epoch count and cosine schedule. Detailed history lowered validation NLL by .03257 versus this control. The basic-history run took 80.55 seconds and peaked at 4,627,364 KiB RSS. The detailed-history run took 87.86 seconds and peaked at 5,542,848 KiB RSS. [Neural ablations and control reproduction](../artifacts/behavior_cloning/neural_results.md)

## Deterministic action diagnostics

The scorer runs the checkpoint over original validation rows on CPU with two Torch threads. It stably orders validation source games by hash and splits them into two sets of 647 games. The tuning half contains 234,985 actions and the assessment half contains 236,233. The search chooses a take threshold or take logit offset that maximizes 16-class hard-decision macro F1 in the tuning half. The threshold chooses the best take slot when the summed take probability meets the threshold. The offset compares the highest quote and take logits after adding the offset to the take logits for the hard decision. Quote wins ties. The offset and threshold apply only when emitting a deterministic action. NLL, calibration and expected sampled take rate use the checkpoint's original probabilities.

The checkpoint is selected on full validation, so these are diagnostics for decision-rule tuning within validation. The test split was untouched.

| Five-epoch checkpoint, assessment half | Joint macro F1 | Take precision | Take recall | Predicted take rate |
| --- | ---: | ---: | ---: | ---: |
| Joint argmax | .25008 | .42154 | .25982 | 5.66% |
| Take probability at least .22 | .27135 | .35485 | .53598 | 13.86% |
| Take logit offset +.50 | .27359 | .32221 | .51693 | 14.72% |

The assessment half had 9.18% observed takes and an expected sampled take rate of 8.97%. Take Brier score was .06664 and 10-bin take ECE was 0.25 percentage points. The per-bin reliability data and checkpoint digest are in the [five-epoch decision results](../artifacts/behavior_cloning/decision_five_epochs.json).

| Sixteen-epoch checkpoint, assessment half | Joint macro F1 | Take precision | Take recall | Predicted take rate |
| --- | ---: | ---: | ---: | ---: |
| Joint argmax | .26048 | .41776 | .29244 | 6.42% |
| Take probability at least .22 | .27665 | .35168 | .57731 | 15.06% |
| Take logit offset +.50 | .27761 | .31596 | .57389 | 16.67% |

The 16-epoch checkpoint assigned an expected sampled take rate of 9.39% on the same assessment games. Take Brier score was .06574 and take ECE was 0.22 percentage points. [Sixteen-epoch decision results](../artifacts/behavior_cloning/decision_sixteen_epochs.json)

| Width-96 detailed-history checkpoint, assessment half | Joint macro F1 | Take precision | Take recall | Predicted take rate |
| --- | ---: | ---: | ---: | ---: |
| Joint argmax | .26958 | .42158 | .29299 | 6.38% |
| Take probability at least .22 | .28937 | .35640 | .58718 | 15.12% |
| Take logit offset +.50 | .28842 | .31819 | .57168 | 16.49% |

For the width-96 checkpoint, the expected sampled take rate was 9.32% against 9.18% observed. Take Brier score was .06517 and take ECE was 0.14 percentage points. The .22 threshold and +.50 offset maximize the tuning objective on their respective grids. Their assessment F1 gains accompany take rates about six to seven percentage points above the recordings. [Width-96 decision results](../artifacts/behavior_cloning/decision_wide.json)

```bash
uv run python imitation_learning/experiments/neural.py --device cuda --threads 2 \
  --batch-size 1024 --shard-window 4 --epochs 5 --history --relative-prices \
  --paired --spread-mask --latency --checkpoint /tmp/neural_figgie_policy.pt
uv run python imitation_learning/experiments/neural.py --device cuda --threads 2 \
  --batch-size 1024 --shard-window 4 --epochs 16 --history --relative-prices \
  --paired --spread-mask --cache-features --cosine-lr --latency \
  --checkpoint imitation_learning/artifacts/behavior_cloning/neural_policy.pt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python \
  imitation_learning/experiments/decision_thresholds.py /tmp/neural_figgie_policy.pt \
  --output imitation_learning/artifacts/behavior_cloning/decision_five_epochs.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python \
  imitation_learning/experiments/decision_thresholds.py imitation_learning/artifacts/behavior_cloning/neural_policy.pt \
  --output imitation_learning/artifacts/behavior_cloning/decision_sixteen_epochs.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python \
  imitation_learning/experiments/decision_thresholds.py imitation_learning/artifacts/behavior_cloning/neural_wide_policy.pt \
  --output imitation_learning/artifacts/behavior_cloning/decision_wide.json
```

## Tree and neural quote ensemble

The 16-epoch neural policy and recent-history tree export were joined on the original validation game ID, round ID and sequence ID. All 471,218 keys were unique and matched across the exports. All labels matched. Each combination keeps neural take probabilities and total quote probability. It changes the relative probabilities of the eight quote slots. The projected variants renormalize the tree over the neural model's enabled quote slots. As a check on the calculation, full replacement without projection has a joint NLL equal to the neural joint NLL plus the change in conditional quote NLL weighted by the validation quote share of 90.786%.

| Quote conditional with 16-epoch neural gate/take | Joint NLL | Joint macro F1 | Quote NLL | Quote acc. |
| --- | ---: | ---: | ---: | ---: |
| Neural alone | 1.746415 | .25979 | 1.640846 | .29699 |
| Tree replacement | 1.727250 | .26871 | 1.619736 | .30884 |
| Tree replacement projected onto neural mask | 1.727103 | .26857 | 1.619573 | .30884 |
| Equal blend with projected tree | 1.723745 | .27018 | 1.615875 | .31174 |

The four variants reproduced the same take conditional NLL of .461375, take conditional accuracy of .77396, take AP of .41585 and expected sampled take rate of 9.42%, versus an observed 9.21%. Unprojected replacement assigned quote probability outside the neural support on 7,822 validation rows. Projection eliminated those assignments and needed no fallback on rows with neural quote mass. With the 50/50 blend, hard argmax assigns takes to 6.83% of rows. The ensemble requires tree scoring in addition to the neural scorer. The measured ~3.4 ms median tree scoring and ~80 μs median neural scoring used precomputed features. The ensemble's end-to-end latency has yet to be measured. [Paired validation metrics](../artifacts/behavior_cloning/decision_hybrid_sixteen_epochs.json) · [Tree export settings and verification](../artifacts/behavior_cloning/trees_results.md)

| Quote conditional with width-96 detailed-history neural gate/take | Joint NLL | Joint macro F1 | Quote NLL | Quote acc. |
| --- | ---: | ---: | ---: | ---: |
| Neural alone | 1.699811 | .26871 | 1.593823 | .31113 |
| Tree replacement | 1.723336 | .27641 | 1.619736 | .30884 |
| Tree replacement projected onto neural mask | 1.723189 | .27623 | 1.619573 | .30884 |
| Equal blend with projected tree | 1.700818 | .27543 | 1.594932 | .31471 |

The same take probabilities give take conditional NLL .44484, conditional accuracy .78106, take AP .42369 and expected sampled take rate 9.34% across all width-96 variants. The 50/50 blend moved predicted argmax takes from 6.42% to 7.10% of validation rows. CPU paired inference uses higher precision for probability scoring and may differ slightly from the GPU epoch logs. [Paired width-96 validation metrics](../artifacts/behavior_cloning/decision_hybrid_wide.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python \
  imitation_learning/experiments/decision_hybrid.py \
  imitation_learning/artifacts/behavior_cloning/neural_policy.pt \
  imitation_learning/artifacts/behavior_cloning/trees_recent_validation.npz \
  --output imitation_learning/artifacts/behavior_cloning/decision_hybrid_sixteen_epochs.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python \
  imitation_learning/experiments/decision_hybrid.py \
  imitation_learning/artifacts/behavior_cloning/neural_wide_policy.pt \
  imitation_learning/artifacts/behavior_cloning/trees_recent_validation.npz \
  --output imitation_learning/artifacts/behavior_cloning/decision_hybrid_wide.json
```

## Goal-suit prediction

Single depth-8 trees compared a bot's current hand, hand with a market snapshot, and hand with public market history. The 1,024-file run used seed 42, with 73,541 action rows across 205 held-out games. Each cell shows accuracy and log loss.

| Inputs | Early | Middle | Late | All |
| --- | ---: | ---: | ---: | ---: |
| Hand | 32.5% / 1.404 | 34.3% / 1.406 | 40.3% / 1.341 | 36.5% / 1.377 |
| Hand and snapshot | 32.8% / 1.441 | 61.7% / 0.957 | 79.9% / 0.499 | 62.3% / 0.879 |
| Hand and history | 33.0% / 1.436 | 64.1% / 0.883 | 87.6% / 0.351 | 66.5% / 0.791 |

The recording-based models show mid- and late-round predictive signal. The sandbox draws its payout target independently, so this result concerns the recorded rounds. Each row is a recorded bot decision and the scores weight those decisions equally.

[Script](goal_suit_ablation.py) · [256-file pilot](../artifacts/behavior_cloning/goal_suit_ablation.csv) · [1,024-file history comparison](../artifacts/behavior_cloning/goal_suit_ablation_1024.csv) · [1,024-file snapshot comparison](../artifacts/behavior_cloning/goal_suit_snapshot_1024.csv)

## Quote-price diagnostic

Conditioned on the actual quoted suit and side, the sandbox default had 2.60 chips mean absolute error across 66,874 quotes from 205 held-out games. Asks were 2.68 chips too cheap on average. The error was concentrated in quotes on an empty side of the book, where mean absolute error was 4.04 chips. A depth-8 regression tree with price clipping against the opposite quote reduced this error to 1.92 chips and overall error to 1.32 chips. This isolates pricing error while holding action selection fixed.

[Script](quote_price_gap.py) · [Held-out pricing results](../artifacts/behavior_cloning/quote_price_gap_1024.json)

## Sandbox trade margins

The frozen opponent sampler ran in-process on CPU. A 64-round pilot selected a two-chip minimum edge for the inventory policy. On 256 fresh seeds, the change gained +0.13 target-averaged chips per round against unmodified inventory, with a paired 95% interval of −1.21 to +1.47. The learned `profit-reward-monitor-best.pt` checkpoint averaged +9.09 realized chips per round and gained +2.85 against inventory, with a paired 95% interval of −1.11 to +6.82.

[Script](sandbox_trade_thresholds.py) · [Pilot](../artifacts/strategy_rl/trade-thresholds-pilot.json) · [Confirmation](../artifacts/strategy_rl/trade-thresholds-confirmation.json)

On a separate 512-round block, the learned checkpoint averaged +3.54 target-averaged chips and −1.37 realized chips per round. The paired target-averaged lead over inventory was +0.25 chips, with a 95% interval of −0.40 to +0.89. Using previous asks to constrain the inventory estimator also produced an inconclusive result on 128 rounds. [Checkpoint holdout](../artifacts/strategy_rl/trade-policy-holdout.json) · [Inventory quote constraints](../artifacts/strategy_rl/trade-quote-bounds.json)

## Sandbox passive quoting

An experimental adapter keeps the inventory policy's taker logic and posts a passive quote when passing if its estimated gain on fill exceeds 0.5 chips. On 256 fresh seeds, the strategy averaged +17.85 realized chips per round and beat take-only inventory by +9.73 chips, with a paired 95% interval of +5.19 to +14.28. Its target-averaged paired lead was +9.78 chips. The adapter uses public observations to choose prices and the sandbox quote method to place orders.

[Script](sandbox_trade_thresholds.py) · [Maker pilot](../artifacts/strategy_rl/trade-maker-pilot.json) · [Maker confirmation](../artifacts/strategy_rl/trade-maker-confirmation.json)

On another 128 paired rounds, replacing the opponent's initial quote prices with the fitted tree still gave the maker a +7.44-chip target-averaged lead over inventory, with a 95% interval of +6.08 to +8.79. The realized lead was +6.26 chips, with a 95% interval of −0.14 to +12.65. Opponent action selection, book clearing, and settlement follow the sandbox in both pricing regimes.

[Pricing stress test](sandbox_quote_price_stress.py) · [Maker stress results](../artifacts/strategy_rl/sandbox_quote_price_stress_128_maker.json)

### Fitting the passive policy

The CPU search compared six combinations of minimum quote edge and empty-book bid and ask. It selected by the smaller of the two mean target-averaged gains over the original maker under default and fitted opponent prices. It used 96 fitting seeds immediately before seed 86000 and 128 fresh holdout seeds starting at 86000. The original 0.5-chip edge, 4-chip bid, and 10-chip ask won selection. Its realized holdout means were +11.13 chips per round at default prices and +11.34 at fitted prices. Both approximate realized confidence intervals crossed zero.

```sh
uv run python -m imitation_learning.experiments.sandbox_quote_price_stress \
  --fit-rounds 96 --rounds 128 --seed 86000 \
  --output imitation_learning/artifacts/strategy_rl/maker-training-86000.json
```

[Fitting report](../artifacts/strategy_rl/maker-training-86000.json) · [Fitting and holdout plot](../artifacts/strategy_rl/maker-training-86000.png)
