# g2log-equity: range-equity EV bot with a noise-aware fallback

## Idea
Every decision is a chip-EV comparison (fold 0; call = equity vs the opponent's estimated range x pot - price; bet/raise = fold% x pot + call% x (equity vs the calling part of the range) + re-raise branch). Two models from g1, merged into one file:
- **Range model (g1-equity v7)** acts by default: percentile bands preflop, weighted combos postflop, fold rates learned per street/size/context with a minimum-defence-frequency prior.
- **Noise-aware model (g1-montecarlo v4)** learns from every hand in the background. Its showdown-scored noise share `u` says how far the opponent's actions track its cards. When u >= 0.9 (only Random gets there, within ~25 hands in self-tests) it takes over. In that mode it uses the observed fold/call/raise and bet/check rates as the response odds.

## Fixes added (found by reading self-test hand histories)
- Facing a 5-bet, the prior fold rate is 5%, not 40%. A 4-bettor at 30bb is committed.
- Preflop shallow-stack commitment: if a call leaves less than the pot behind, the hand is priced as all-in (no realisation discount), and the bot shoves or folds. Calling a maniac 4-bet and then folding the flop had cost ~14bb a time.
- The numba evaluator is warmed up at import. v5 logged 51 time-outs from first-call compile.

## Log (3000 pairs unless noted; field bb/100, ±9)
- v1 (g1-montecarlo + preflop floor/5-bet fixes, 2000 pairs): 208.5. No gain over its parent (214.7).
- v3 router (g1-equity v7 + MC fallback for noisy opponents): **220.7**. Random rose from 523 to 610, as predicted. Everything else matched g1-equity v7 (210.9).
- v4 5-bet prior: 220.0
- v5 commitment rule: 215.1 (51 time-outs)
- v6 warm-up + empirical rates in noise mode: 218.9, 0 time-outs. Random did not move (576).

v3–v6 are all inside each other's noise. **Submitted v6** because each change fixes a mechanism I could see in hand histories rather than a tuned constant, and the warm-up removes the time-out risk.

## Expectation on sealed decks
About +205 to +220. The router gain (Random ~+80 → field ~+10) comes from a model switch, not from tuning, so it should carry over. Weakest matchups: the 100bb solver (~70–80) and Nit/TAG (~115). Turn barrels into the solver's calling range are the main leak I could not fix.
