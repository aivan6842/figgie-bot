# Shared-suit neural policy

The policy maps each suit through the same two-layer MLP. A second shared MLP scores that suit's quote and take slots from its embedding, the mean and maximum of all four embeddings, and global time and cash features. The paired configuration also uses the suit's same-color partner embedding. There is one softmax over the 16 masked logits. Take probability is the sum of the eight take probabilities.

All runs used seed 42, width 48, AdamW at 0.002, batch size 1,024, and 1,452,916 original training actions. Validation used all 471,218 original actions, including 43,418 takes. The audit covered both splits and found zero target actions excluded by resource or take masks. A quote bid requires at least one chip and a quote ask requires a held card of that suit. A take requires a price of 1–99, a resting quote from another seat, and a held card or enough cash for the trade. The spread mask additionally excludes both quote slots when both resting prices exist with spread at most one, and excludes quote asks when the resting ask is one. This extra condition also excluded zero targets. Exactly 6.638% of validation takes had one eligible take slot.

The history features summarize previous quotes and fills by suit and seat relative to the actor. They include the last 16 events' quote count, earlier round quote counts, preceding quote price and age, round peak price, and buy and sell counts. Shards contain complete rounds. The history sort uses game, round, and sequence ID. In a 22-round shard check, changing the current and later action price and suit left the current and earlier features identical, and the history correctly reset at every round boundary.

## Validation

| Configuration | Epoch | Parameters | Joint NLL | Macro F1 | Take AP | Quote acc. | Quote NLL | Take acc. | Take NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Take mask only | 2 | 10,900 | 1.83629 | .24940 | .37071 | .28492 | 1.71308 | .73739 | .57705 |
| Resource quote mask | 2 | 10,900 | 1.82351 | .24880 | .37816 | .28565 | 1.70534 | .74584 | .54483 |
| Resource and spread quote mask | 2 | 10,900 | 1.82125 | .24852 | .37859 | .28673 | 1.70215 | .74391 | .54985 |
| Spread mask, paired suits and relative prices | 2 | 13,540 | 1.82422 | .24265 | .37117 | .28616 | 1.70209 | .73822 | .56599 |
| Spread mask, paired suits, relative prices and history | 2 | 16,036 | 1.80783 | .24776 | .38432 | .28864 | 1.68854 | .74365 | .54439 |
| History, highest five-epoch macro F1 | 4 | 16,036 | 1.78284 | .26007 | .39932 | .29145 | 1.66988 | .75886 | .50259 |
| History, lowest five-epoch NLL | 5 | 16,036 | 1.77956 | .24971 | .40088 | .29260 | 1.66961 | .76231 | .49212 |
| Width 48 history, highest macro F1 | 11 | 16,036 | 1.75332 | .26636 | .41187 | .29561 | 1.64607 | .77106 | .47060 |
| Width 48 history, lowest NLL | 16 | 16,036 | 1.74641 | .25978 | .41585 | .29699 | 1.64084 | .77401 | .46138 |
| Width 96 basic history, highest macro F1 | 11 | 55,108 | 1.74068 | .26871 | .41537 | .29923 | 1.63366 | .77320 | .46479 |
| Width 96 basic history, lowest NLL | 16 | 55,108 | 1.73238 | .26192 | .41816 | .30032 | 1.62694 | .77696 | .45436 |
| Width 96 detailed history, highest macro F1 | 11 | 58,180 | 1.71645 | .27524 | .41920 | .30657 | 1.60872 | .77565 | .45923 |
| Width 96 detailed history, lowest NLL | 16 | 58,180 | **1.69981** | .26865 | .42370 | .31110 | 1.59383 | .78117 | .44483 |

Quote and take slot metrics condition on the recorded action type. Every take is labeled by the side of the resting quote that was filled. Joint macro F1 uses the hard argmax over the 16 joint classes. For policy sampling, the mean take probability measures the expected take rate over the evaluated observations.

At two epochs the resource mask lowered quote NLL by 0.00774. The additional spread constraint lowered it by 0.00319. Partner embeddings and relative prices together produced similar quote metrics and worse take metrics at two epochs. Adding causal history to that configuration improved joint NLL by 0.01638 at the same epoch, and training it through five epochs improved all conditional slot metrics. History is the only ablation that changed access to earlier events.

The detailed history adds time since the last quote and take at each side, recent price changes, last price relative to the actor's last quote, and the actor's last four actions with suit, side, type, price and age. The detailed features passed the current-event exclusion check. With basic history at epoch 16, widening from 48 to 96 lowered NLL by 0.01403. Adding detailed history at width 96 lowered it a further 0.03257 and lowered quote NLL by 0.03311. Joint NLL selects the saved [width-96 detailed checkpoint](neural_wide_policy.pt) and [width-48 checkpoint](neural_policy.pt). Reloading the saved weights reproduced the original model's logits. Both models passed a same-color-pair-preserving suit permutation check, and assigned exactly zero probability to masked actions.

The width-96 model's mean take probability was 9.342% on validation, compared with the observed rate of 9.214%. Its take Brier score was .06539 and ten-bin expected calibration error was .00141. Hard joint argmax selected a take on 6.424% of rows. Thresholding the marginal take probability at 0.50 selected a take on 2.249%.

## Runtime

| Run | Wall time | Peak RSS | CPU median | CPU p95 |
| --- | ---: | ---: | ---: | ---: |
| Take mask only, 2 epochs | 24.60 s | 1,478,868 KiB | 82.2 μs | 111.1 μs |
| History, 5 epochs | 104.76 s | 2,187,096 KiB | 80.0 μs | 89.5 μs |
| Width 48 history, 16 cached epochs | 81.16 s | 4,606,984 KiB | 84.4 μs | 94.9 μs |
| Width 96 basic history, 16 cached epochs | 80.55 s | 4,627,364 KiB | 95.5 μs | 109.5 μs |
| Width 96 detailed history, 16 cached epochs | 87.86 s | 5,542,848 KiB | 93.7 μs | 104.1 μs |

Single-row scoring used one Ryzen 5 5600X CPU thread with prepared features. It included the forward pass, mask and softmax across 2,048 decisions. Feature calculation and model loading were outside the timed region. The 16-epoch training runs cache the same float32 feature arrays in RAM, with ~3 to 4 seconds per training epoch after the first pass.

## Reproduction

Run from the repository root. The experiments used the host RTX 3070 with two PyTorch CPU threads and a four-shard shuffle window.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
experiment=imitation_learning/experiments/neural.py
uv run python "$experiment" --audit
uv run python "$experiment" --audit --spread-mask
opts="--device cuda --threads 2 --batch-size 1024 --shard-window 4"
uv run python "$experiment" $opts --epochs 2 --latency
uv run python "$experiment" $opts --epochs 2 --quote-mask
uv run python "$experiment" $opts --epochs 2 --spread-mask
uv run python "$experiment" $opts --epochs 2 --spread-mask --paired --relative-prices
uv run python "$experiment" $opts --epochs 5 --spread-mask --paired --relative-prices --history --latency
uv run python "$experiment" $opts --epochs 16 --cosine-lr --spread-mask --paired --relative-prices \
  --history --cache-features --latency --checkpoint imitation_learning/artifacts/behavior_cloning/neural_policy.pt
uv run python "$experiment" $opts --epochs 16 --width 96 --cosine-lr --spread-mask --paired \
  --relative-prices --detailed-history --cache-features --latency \
  --checkpoint imitation_learning/artifacts/behavior_cloning/neural_wide_policy.pt
uv run python "$experiment" $opts --epochs 16 --width 96 --cosine-lr --spread-mask --paired \
  --relative-prices --history --cache-features --latency \
  --checkpoint /tmp/neural_wide_basic_policy.pt
```
