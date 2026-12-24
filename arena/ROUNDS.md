# Rounds

| Round | Hypothesis | Result | Kept |
|---|---|---|---|
| 0 | Harness: engine with antes and pot-limit, gate, two-table duplicate, ledger, seal | 43 tests pass; template bot +60 field at 300 pairs (smoke ledger, not kept) | yes |
| 1 | Six agents, one family each, 12 backtests, build a bot that holds up on sealed decks | 5 submitted, 1 stopped by the usage limit after 2 tries. Backtests: montecarlo +215, equity +211, exploit +145, shortstack +126, solver +83 | yes |
| 1a | Agents' harness reports are real holes | 3 holes confirmed (re-exported numba compiler, hand_over outside the time bank, generous time-bank floor). Closed before generation 2; none of the 5 submissions used them | yes |
| 1b | Interim check on 3,000 fresh public decks (not sealed, not shown to agents) | scores within ~5 of backtests: duplicate scoring at 1,000-3,000 pairs leaves little room for luck. Solver bot +83 ties the 10-line pot-odds baseline +84 | info |
