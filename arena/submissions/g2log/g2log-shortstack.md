# g2log-shortstack: shallow-stack commitment rules on a range-weighted Monte Carlo EV bot

## Idea
Base: g1-montecarlo v4 (+215), the strongest g1 bot: combo-weighted opponent range, Monte Carlo equity, learned response frequencies and noise share u, EV-max action. On top of it I added shallow-stack theory for 30bb pot-limit with antes:
- **SPR realization:** the out-of-position realization discount fades to zero as the stack-to-pot ratio after the action goes to 0. A committed stack realizes all of its equity.
- **Commit-or-fold preflop:** facing a 3-bet or more with SPR <= 2.5 after calling, the call is priced as the whole stack going in (equity vs range x final pot). The only options are fold, call or max raise. A stack committed preflop is never folded postflop: it bets or shoves the pot-limit max.
- **Pot-limit sizing:** a min-raise size preflop (style bots are size-blind there, so steals can be cheap).
- **Learned postflop thresholds:** each opponent's value-bet and raise thresholds come from a grid posterior scored on showdown hands. The fixed TAG-like 0.65/0.82 is gone; self-tests recover about 0.55 for Maniac and 0.58 for LAG.

## Log (dev decks, field bb/100, 2000 pairs unless noted)
v1 SPR realization + min-raise on all streets: 219 (1bb postflop stabs; pot-odds fell to 157). v2 preflop-only min-raise + "no crumb raises" rule: 205. v3 without the crumb rule: 215. v4 + learned thresholds: 217. v5 + commit-or-fold: 216. v7 + empirical noise frequencies: 212 (refuted). v8 + postflop min bets again: 217 (v1's per-opponent pattern did not replicate). **v5 at 3000 pairs: 215.4 ± 9.**

## What the log showed
Every change landed within noise of the base, around 215. Per-opponent swings of ±40 between near-identical versions are noise, not signal. Diagnostics (outcome buckets per betting line) did find a real leak: calling 3-bets and then folding the flop (about -7bb each vs TAG/LAG). The commit rule removes it, but the field score did not move measurably.

## Submitted: v5
Chosen on principle over tuning. It is the same as the base within noise, and it adds consistent shallow-stack logic with no constants fitted to the dev decks. **Expect about +195 to +215 on sealed decks.** Random is a third of the field score and most of its variance.

## Harness notes
Nothing new beyond g1's reports. Guarded correctly masks unshown hole cards in `hand_over`.
