# g2log-montecarlo: range-weighted Monte Carlo, with the opponent model learned per opponent

## Idea
Built on g1-montecarlo v4, the best bot in the g1 log. It keeps a weight on each of the opponent's 1326 hands and updates it with a likelihood for every action they take. It finds our equity against that range with Monte Carlo runouts, and picks the legal action with the highest EV under the same response model. I made four changes:
1. **Threshold grid (v1).** The opponent's postflop value-bet threshold, raise threshold, respect (discount per bet of ours) and call margin are now learned for each opponent. A Bayesian grid scores them by marginal likelihood over the range, or exactly on hands shown at showdown. g1 had them fixed. In self-tests the learned values land close to each style's real ones. Pot-odds rule went from about +215 to +253.
2. **Bluff rates.** Bluff and bluff-raise rates come from ratio estimators with pooled priors. g1's slow SGD had not converged on the turn and river.
3. **Noise share (v5, the main gain).** The share `u` of actions unrelated to hand strength is now predicted by the opponent's overall fold/call/raise frequencies. Before, it used the strength model averaged at the current price. Noise does not depend on bet size. This gave +214 to +225 at 2000 pairs.
4. **Smaller fixes.** Fewer runouts for speed (20 on the flop, 14 on the turn), a one-third-pot size, and a fix for all-in calls: the range update and stats no longer treat them as excluding the raising hands.

## Log (dev decks, field bb/100)
At 2000 pairs: v1 214.0, v2 213.5 (OOP check valued with a check-raise branch), v3 210.7 (ratio estimators), v4 200.5 (learned preflop realisation k, **refuted**: it fell 50 vs the pot-odds rule), v5 224.9.
At 3000 pairs: v6 229.2 (speed), v7 222.0 (limp-reraise branch, dropped), v8 233.5 (one-third pot), v9 233.8 (all-in fix).

**Submitted: v9.** Its score matches v8, and it adds a correctness fix. v6, v8 and v9 are all within noise of each other.

## Expectation on sealed decks
About +215 to +230. Everything except a few round priors is learned online in each match, and nothing is tuned to the dev decks. But I picked the best of several tries, so expect some shrinkage. The weakest matchups are Nit, TAG, LAG, Maniac and the solver (about +110 to +140 each). g1-equity still beat this family vs Maniac by about 40. I could not find the cause.

## Harness notes (reported, not used)
- A decision runs at 2.3-6 ms under shared load, against an 8 ms bank. v5 had one time-out. Runouts were cut for that reason.
- Backtests on the same decks are paired across versions: the first N decks do not depend on the pair count. So version-to-version noise is smaller than the ± band.
- g1 also reported that re-exports get past the module-name import gate.
