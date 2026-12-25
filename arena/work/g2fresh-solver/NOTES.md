# g2fresh-solver: CFR+ tables for Ante Up, played as restricted Nash responses

## Idea
A small vectorised CFR+ solver (cfr.py) runs offline. Its tables, embedded as literals, make every
on-tree decision:
- **Preflop**: the full pot-limit preflop tree over 169 hand classes, using the card-removal equity
  matrix. Flop leaves are valued with an equity-realisation model in which out-of-position weak
  hands realise less.
- **Postflop**: one-street pot-limit toy games over 16 strength buckets (the percentile of equity
  vs random). The bucket-vs-bucket showdown matrices were measured offline. Starting bucket
  distributions come from the solved preflop ranges of each preflop line (limp, small open, pot
  open, iso, 3-bet pot), with one table per SPR.
- **Restricted Nash response** (Johanson et al.): with probability p the opponent plays a fixed
  threshold model (tight, aggro, passive or field-average), and otherwise it is a free CFR player.
  The bot picks a model online from the opponent's postflop aggression, fold-to-bet and SB
  first-in rates. A "random" class, picked out by its many distinct bet sizes, uses the pure
  equilibrium preflop table.
- Gaps (off-tree lines) fall back to simple pot-odds rules. Fewer than about 2% of decisions use
  them.

## Log (1000 pairs unless noted)
| v | change | field |
|---|---|---|
| 1 | pure equilibrium tables | +69 |
| 2 | multi-street postflop solve with bucket transitions | +55 (dropped) |
| 3 | per-street RNR, p=0.5 | +76 |
| 4/5 | OOP realisation penalty + line-specific ranges | +85 |
| 6 | four opponent-model postflop table sets | +98 |
| 7 | per-model preflop RNR tables | +101 |
| 8 | seat-aware classifier + random class | +98 |
| 9 | RNR p=0.75 | **+137**; 3000 pairs: **+122.5 ± 8.4** |
| 10 | RNR p=0.9 | +135 |

The change that mattered most was diagnostic. As BB, v3 defended 100% against opens and lost
about 1bb/hand relative to folding, because its postflop play does not realise equity with junk
hands. Re-solving preflop with that penalty fixed TAG (-15 to +31). Raising the RNR weight from
0.5 to 0.75 gave +38. Going to 0.9 gave nothing more.

## Submitted: v9
It scored as high as v10 while keeping more weight on the free equilibrium player. That keeps it
less exploitable against opponents that don't fit the models, such as the 100bb solver.

## Expectation on sealed decks
About +110 to +125. The opponents' styles are fixed and the tables were tuned on structure (model
weight, classifier thresholds), not deck by deck. I made 10 backtests, so a few points of
selection haircut is fair. The weakest spots are the 100bb solver (+6 to +27) and LAG/Maniac
(+34 to +100, noisy).

## Harness notes
Each duplicate table keeps the bot in one fixed seat for the whole match. A bot instance never
sees the opponent in the other seat, so online opponent models have to be seat-aware. I found
nothing exploitable.
