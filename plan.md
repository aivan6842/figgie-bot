# Bayesian strategy implementation plan

Goal: maintain beliefs about the hidden deck and opponents' hands, update those
beliefs from market events, and buy or sell when a trade has positive expected
marginal value. Start with terminal payout assuming no further trades; modeling
future trading is a later extension.

## 1. Represent the 12 deck configurations

- [ ] Create a 4 x 4 matrix: rows are target suits; columns are 8-count suits.
- [ ] For target t, the other suit of the same color is the 12-count suit c.
- [ ] Mark entries invalid when the 8-count suit equals c. The diagonal is valid:
      the target itself can have 8 cards.
- [ ] Assign counts 12 to c, 8 to the selected short suit, and 10 to the others.
- [ ] Compute each configuration's weight from the initial hand h:

      weight(t, e) = prior(t, e) * product_s choose(deck_count(s), h[s])

      Assume a uniform prior over the 12 configurations initially. Normalize the
      weights. These are posteriors given the initial hand, not unconditional priors.
- [ ] Preserve all 12 weights rather than immediately collapsing to four targets.
      Sum across a row when target probabilities are needed.

Check: weights sum to one; impossible hands have zero weight; summing across each
row matches the existing compute_priors result under the same assumptions.

## 2. Implement payout and marginal trade value independently

- [ ] Write a pure payout function for one fully specified world.
      Each goal card pays 10. The remaining bonus is 200 - 10 * goal_card_count:
      100 or 120. Players with the largest goal holding split it equally.
- [ ] Write hypothetical transfers that move one card between the actual two
      counterparties, without mutating the underlying world.
- [ ] Compute buy value = payout after transfer - payout before transfer.
- [ ] Compute sell value = payout before transfer - payout after transfer.
- [ ] Account for ties and for taking a card away from, or giving one to, a rival.
      Buying and selling can have different thresholds.

Check: no-bonus baseline is 10 * P(target = suit). Exercise sole wins, ties,
breaking ties, losing the lead, and trades with different counterparties.

Rules reference: https://www.figgie.com/how-to-play

## 3. Initialize sampled hidden worlds

- [ ] Establish player count, seat identities, and initial hand sizes. The current
      MarketState does not explicitly provide the roster; supply configuration or
      extend the input rather than guessing from a temporarily missing quote.
- [ ] For each possible deck configuration, remove our initial hand and randomly
      deal the remaining cards among opponents without replacement.
- [ ] Start with a configurable sample count, for example 1,000 per configuration.
      If configuration d gets K_d samples, each receives weight P(d | hand) / K_d.
- [ ] Store deck configuration, initial hands, current hands, and sample weight.
- [ ] Use a reproducible random generator and preserve its state across decisions.

Check: every world conserves all 40 cards, matches our hand, and has valid initial
hand sizes. Opponent hands are dependent; do not sample their suit counts independently.

These are Monte Carlo samples of hidden states. Exact enumeration is an alternative,
not a different inference principle. Initial terminal-bonus calculations can enumerate
only opponents' goal-card counts, but richer market updates may require full hands.

## 4. Make event ingestion reliable before learning from trades

- [ ] Process each event exactly once and in order. Snapshot repetition must not
      repeatedly increase confidence.
- [ ] Accumulate round history: recent_trades is capped at 30 and is not a complete
      event log. Prefer stable event IDs or a reliable sequence from the adapter.
      Identical-looking trades can be distinct; tuple equality alone is insufficient.
- [ ] Capture quote context and the aggressor (who accepted the quote), if available.
      Current Trade contains buyer and seller but no explicit aggressor.
- [ ] Handle unknown counterparties, missing events, reconnects, and round resets
      explicitly. Do not fabricate ownership updates when identities are unknown.
- [ ] Require initialization at the initial deal for the initial-hand likelihood;
      a mid-round hand is not a random starting hand. Define a separate recovery path.

Check: replaying an overlapping snapshot changes neither weights nor holdings twice.

## 5. Specify an opponent-behavior likelihood

This is the main modeling decision. Sampling or enumeration alone cannot learn
from prices: we need P(observed action | world, prior public history).

- [ ] Begin with completed trades, giving passive quotes no or weak influence.
- [ ] For each hypothetical opponent, derive beliefs from their own initial hand
      and available public history. Never give them the world's true target suit.
- [ ] As a first approximation, model acceptance probability as increasing with
      perceived surplus, using a smooth function such as a logistic curve.
      A per-card belief value can be an initial baseline, but omitting the bonus
      is an explicit limitation of that opponent model.
- [ ] Distinguish active acceptance from posting a passive quote. If aggressor
      identity is unavailable, marginalize over possibilities or use a deliberately
      weaker likelihood; do not pretend both sides actively accepted the price.
- [ ] Condition on the available opportunity. An acceptance model alone is not a
      full model of which quote appears or which trade happens next.
- [ ] Include a world-independent noise component:

      L(action | world) = (1 - epsilon) * L_model(action | world)
                          + epsilon * L_noise(action)

      Choose a noise distribution that allows unusual prices and has the same
      observation meaning as the modeled likelihood. Calibrate epsilon from data.
- [ ] Avoid treating extreme offers or tiny bids as fair-value estimates. A sell
      offer at 90 or bid at 1 can be plausible under many different beliefs and
      should usually provide little evidence.
- [ ] Avoid counting derived market summaries and their underlying trades as
      independent observations. Never repeatedly count an unchanged quote.

Check: extreme passive quotes do not overwhelm beliefs; repeated informed-looking
actions shift beliefs gradually; noisy behavior does not eliminate all worlds.

## 6. Update beliefs and ownership on each new event

- [ ] Evaluate the event likelihood using each world's pre-event hands/history.
- [ ] For completed trades, set likelihood to zero if the seller could not hold
      the card, then update weights:

      new_weight[w] = old_weight[w] * likelihood(event | w)

- [ ] Normalize, using log weights if necessary for numerical stability.
- [ ] Apply the completed transfer to each surviving world's current hands.
- [ ] Reconcile our sampled hand with the observed hand and check card conservation.
- [ ] Obtain target probabilities by summing weights by target configuration.
- [ ] If all weights vanish, diagnose missing events, model mismatch, or inadequate
      samples. Recover from known constraints; never silently normalize zeros.

Important: market behavior is evidence, not ground truth. The posterior should
retain uncertainty rather than selecting only the most likely configuration.

## 7. Maintain useful particle coverage

- [ ] Monitor effective sample size: ESS = 1 / sum(weight[w]^2).
- [ ] Resample when ESS becomes too small, using a configurable threshold.
- [ ] Recognize that resampling only duplicates existing worlds. It cannot recover
      a target configuration or hand assignment that has disappeared.
- [ ] Add rejuvenation or fresh conditional proposals that respect our hand,
      observed transfers, and the target posterior. Account for proposal weights
      or use a valid posterior-preserving move; do not just inject arbitrary worlds.

## 8. Turn weighted worlds into decisions

- [ ] For each executable quote, compute marginal payout change across the same
      weighted worlds before and after the hypothetical transfer.
- [ ] Expected buy profit = weighted buy value - asking price.
- [ ] Expected sell profit = bid price - weighted sell value.
- [ ] Trade only when profit exceeds a configurable margin for estimation error
      and model uncertainty. Enforce cash, inventory, and own-quote restrictions.
- [ ] If evaluating a seller's offer, condition appropriately on their ability to
      supply that card. Do not perform impossible hypothetical transfers in worlds
      where they have none; treat that evidence consistently in the quote model.
- [ ] Begin with one action per decision. Recompute after fills rather than treating
      several individually profitable trades as independent of inventory changes.
- [ ] Log posterior targets, EVs, prices, decision margins, and sample diagnostics.

Limitation: these values assume settlement immediately after the trade. Early-round
resale opportunities, future competition for the bonus, and information gained from
future trades are not included. Future rollouts require an additional behavior model.

## 9. Validate incrementally

- [ ] Unit-check configuration weights, payouts, transfers, and event deduplication.
- [ ] Compare Monte Carlo terminal EV against exact small-state calculations before
      introducing market learning; compare multiple seeds and sample counts.
- [ ] Replay recorded rounds without submitting orders. Compare hand-only beliefs
      against market-updated beliefs and inspect failures.
- [ ] Evaluate calibration against revealed targets and hands, not just profitability.
- [ ] Test adversarial quotes, noisy opponents, missing trades, and reconnects.
- [ ] Tune likelihood/noise parameters on separate data from evaluation rounds.
- [ ] Benchmark within the decision timeout and preserve inference state according
      to the strategy worker's checkpoint lifecycle.

Suggested order: configuration posterior -> payout engine -> sampled worlds ->
reliable event replay -> explicit likelihood -> Bayesian updates -> dry-run EV
decisions -> calibration and robustness -> optional future-trading simulation.

## Implementation status

Implemented in `strategies/bayesian_strat.py`: configuration posterior, sampled
initial/current hands, reproducible checkpointable RNG, settlement and marginal
EV, completed-trade price likelihood with noise, ownership updates, history-count
reconciliation, posterior diagnostics, fresh-proposal rejuvenation, and one-action
execution thresholds. Adapter/model additions supply roster and total trade count.

The first behavior model uses a normalized conditional trade-price distribution,
not a quote-acceptance model. It excludes passive quote prices and does not yet
model opponents learning or valuing the bonus. Mid-round initialization and
unrecoverable history gaps stop decisions until a fresh round rather than inventing
missing history. See strategies/README.md for assumptions and configuration.

Validation includes automated conservation, posterior, payout/tie, duplicate-event,
checkpoint, extreme-quote, four/five-player and missing-history checks. Recorded-round
calibration, held-out performance evaluation, and future-trading rollouts remain
research/evaluation tasks requiring suitable round data; they are not completed.
