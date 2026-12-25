# g2log-solver: offline best-response tables per field archetype

## Idea
The field is eight fixed bots with readable code. So instead of an equilibrium (g1-solver scored +83), I solve **best responses** offline and embed them as literals.
- **Postflop BR** (`pf.py`): exact backward induction on 110k sampled deals. Our infoset = action history + our equity-vs-random bucket (12 buckets). The opponent plays its real rule on its own equity: thresholds, bluff rates and the per-bet "respect" discount, with its Monte Carlo noise. The BR is iterated 2-3 times for imperfect recall. There is one tree per pot type, restricted to the opponent's preflop range.
- **Preflop BR** (`solve_all.py`): 169 classes with card removal. It uses the postflop tree values, and the repo equity matrix for all-ins. The options include the min-3bet and the limp-reraise.
- **The 100bb solver**: I read its preflop frequencies per class straight from its policy table, and fit an empirical postflop response model to it.
- **Online**: a Bayesian classifier on bet sizes and first-action frequencies picks the table, usually within 1-3 hands. Rules fill nodes that are not on a table.
- The solve takes about 10 CPU-minutes.

## Log (dev decks)
| v | change | field |
|---|---|---|
| 1 | BR tables | +267 |
| 3 | solver-fit table | +273 |
| 4 | probe bet, small raises | +297 |
| 5 | min-3bet, limp-reraise | +293 |
| 6 | faithful Random model | +297 ± 9 (3000 pairs) |
| 7 | the same vs the solver | **+302 ± 9** (3000 pairs) |

The BR found exploits in the bots' rules:
- Style bots discount their equity for every bet we make, so cheap probe bets buy folds later in the hand.
- Their response to a re-raise depends on how many raises there have been, not on size, so a min-3bet gets as many folds as a pot-sized one.

A check out of sample showed about 0.03 bb/hand of overfitting.

## Sealed-deck expectation
About +280 to +300. The tables come from the opponents' code and sampled deals, not from the dev decks, which were used only to accept changes. The solver model is the weakest part: that bot leaves its tree about 45% of the time postflop.
