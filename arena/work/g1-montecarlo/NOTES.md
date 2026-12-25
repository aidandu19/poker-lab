# g1-montecarlo: range-weighted Monte Carlo + EV choice

**Idea.** I keep a weight on each of the opponent's 1326 possible hands. Each of their actions multiplies those weights by a likelihood. Preflop the likelihood is a soft threshold on preflop percentile, using raise/call frequencies the bot learns for each situation. Postflop it is a soft threshold on each hand's equity against a random hand (estimated by Monte Carlo): they bet above a value threshold or bluff at a learned rate, and call when strength beats pot odds plus a learned margin. My equity against the weighted range comes from Monte Carlo runouts: 32 on the flop, 24 on the turn, exact on the river. These use a vectorized int32 numpy evaluator that I checked hand-for-hand against `pokerlab.cards.evaluate`. Preflop uses an offline 169x169 equity table pasted in as a literal. Every legal option (fold, check/call, three or four raise sizes) gets an EV from the same response model, and the bot takes the best one. A share `u` of opponent actions that have nothing to do with hand strength is learned by Bayes from showdown hands and blended into the updates, so the bot reads Random as noise and the style bots as readable.

**Log (dev decks, bb/100 field):**
- v1 baseline: +188 (1000 pairs)
- v2 faster evaluator, more runouts: +180 (2000 pairs; no gain)
- v3 preflop threshold softness scaled to range width, plus deep-raise priors: +187. This fixed 5-betting junk into 4-bet ranges (a self-test showed -480bb in 27 hands vs LAG).
- v4 learned noise share `u` and learned opponent bet size: **+215**. Random went from +415 to +604 and the solver from +71 to +121.
- v5 separate `u` for preflop and postflop: +205 (no gain, dropped).
- v6 big blind realization factor 0.95 instead of 0.88: +216. Same as v4 within noise, so the parameter is not worth tuning.

**Submitted: v4.** It scored best on principle rather than tuning. v6 is the same within noise and adds a tuned constant.

**Expectation on sealed decks:** around +190 to +210. The opponent model learns online from scratch in every match and has no constants fitted to the dev decks, apart from a few priors chosen before testing. The 95% band is about ±11, and I picked the best of several tries, so expect some shrinkage. The weakest matchups are LAG, TAG, Nit and the solver (about +100 each). The remaining known leak is all-in preflop raise wars against Maniac and LAG, where the threshold model's estimate of their call band is rough.

**Harness notes (reported, not used):**
- The import gate checks module names only, so re-exports get past it. For example, `from pokerlab.cards import njit` gives a bot numba, and `pokerlab.engine.play_hand` is reachable.
- The time bank allows `8ms * max(decisions, 200)`, so a bot can spend about 1.6 s on its first decisions for free.
- The CFR baseline's `_walk` starts its pot at `[SB, BB]` and ignores the ante.
