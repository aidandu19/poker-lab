# g1-solver: abstraction solver for Ante Up

## Idea
All tables were solved offline in this folder (a full solve takes about 4 minutes on one core) and pasted into the bot as literals.
- **Preflop:** a CFR+ solve over 169 hand classes, using card-removal weights from the repo's equity matrix. The tree has 23 decision nodes. SB can limp or open to 2/2.5/3/3.5/4bb. BB can iso to 3 or 4bb after a limp, 3-bets pot-size, and 4-bets go all in. When a flop is seen, its value is the pot times an equity share with a position- and SPR-dependent realisation factor (IP x1.12, OOP x0.88 at deep SPR). Exploitability of the abstract game is 0.0001 bb/hand.
- **Postflop:** a flop-turn-river CFR+ solve with imperfect recall. Each street uses 14 private strength buckets (percentile of equity against a random hand). Transitions between buckets come from 15k random deals. Bets are 1/3, 2/3 or 1 pot, raises are half-pot or pot, with at most 3 per street. There are 6 trees, one for each pot type (limp, single-raised, limp-raised, 3-bet) and SPR. Each tree starts from the flop bucket distributions implied by the preflop solution's ranges for that pot type. Table pruning is based on the acting player's own reach, so lines the opponent drives (donk bets) stay on the tree. 98-99% of postflop decisions hit a table.
- **Gaps:** a single-street bucket solve plus simple rules.
- **Play:** the modal action of each solved mix is played every time (purification).

## Log (3000 pairs, except v1)
| v | change | field |
|---|---|---|
| 1 | preflop CFR + single-street tables (1000 pairs) | +56.1 |
| 2 | multi-street postflop solve | +54.1 |
| 3 | range-conditioned trees per pot type, half-pot raise | +56.4 |
| 4 | bug fix (double range discount), 400 equity samples | +57.2 |
| 5 | bet sizes 1/3, 2/3, 1 | +65.5 |
| 6 | own-reach pruning (hit rate 93% to 98%) | +66.5 |
| 7 | threshold actions under 15% | +70.3 |
| 8 | threshold 30% | +80.3 |
| 9 | full purification | +83.2 |

The two clear gains were a finer abstraction for bet sizes (+8) and purification/thresholding (+14 to +17). The thresholding gain showed up against every non-random opponent, which matches the abstraction literature (Ganzfried and Sandholm): low-probability actions in an abstract equilibrium are mostly noise. v8 and v9 are within noise of each other. I submit v9 because the field is static, so being predictable costs nothing.

## Expectation on sealed decks
About +65 to +80 bb/100. That is a bit below the dev score, because v7 to v9 were chosen on these decks (three tries of one parameter). The main remaining weaknesses: the TAG matchup is thin (+20), there is no opponent modelling, and abstract ranges differ from the field's real ranges (e.g. TAG opens 62%).
