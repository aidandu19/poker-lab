# Rounds

| Round | Hypothesis | Result | Kept |
|---|---|---|---|
| 0 | Harness: engine with antes and pot-limit, gate, two-table duplicate, ledger, seal | 43 tests pass; template bot smoke run (scratch ledger, not kept) | yes |
| 1 | Six agents, one family each, 12 backtests, build a bot that holds up on sealed decks | 5 submitted, 1 stopped by the usage limit after 2 tries (logged as did not finish). Backtests: montecarlo +215, equity +211, exploit +145, shortstack +126, solver +83 | yes |
| 1a | Agents' harness reports are real holes | 3 holes confirmed (re-exported numba compiler, hand_over outside the time bank, generous time-bank floor). Closed before generation 2; none of the 5 submissions used them | yes |
| 1b | Interim check on 3,000 fresh public decks (not sealed, not shown to agents) | scores within ~5 of backtests. Solver bot +83 ties the 10-line pot-odds baseline +84 | info |
| 2 | Reading generation 1's log makes a generation-2 agent better than a fresh agent with the same brief | Sealed main field: log beat fresh in 5 of 5 families, +81 ± 71 bb/100 (t = 3.16, 4 df), median +61, +56 without the solver pair. Held-out opponents: 5 of 5, +42. Caveat: most log agents forked g1-montecarlo and 2 of 5 did not beat it | yes |
| 2a | A best response to the readable field generalises | No. g2log-solver: 1st on the main field (+309), 7th against held-out opponents (+135), last at the final table (−200 average vs the other five finalists) | finding |
| 2b | Sealed scores shrink from backtests (selection bias) | No: 13 of 15 rose, average +5.9. Shared deck luck; duplicate scoring at 8,000 pairs left little room for card luck. The real overfitting was to opponents (2a) | finding |
| 3 | Fresh critic pass (poker researcher, quant lead, security, hiring manager) | 8 fixes. Biggest: two table copies of a bot shared module memory, so a bot could pass a deal from table 1 to table 2. Fixed with one module per table and a test that fails on the old code; static audit of all 15 submissions found no module- or class-level state written during play, so scores stand. Also: t-interval instead of normal band, seed-claim wording, honour-system budget disclosed, score without Random, time-outs shown | yes |
