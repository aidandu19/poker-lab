# g2fresh-montecarlo: range-inference Monte Carlo EV bot

## Idea
Every decision: (1) rebuild the opponent's range over all 1326 combos from this hand's
actions, (2) compute my equity against it (exact class-matrix lookup preflop, Monte Carlo
runouts on flop/turn, exact enumeration on the river), (3) score fold / call / several
raise sizes with a one-step EV model and take the best.

Range narrowing is driven by frequencies learned across hands for this opponent: how
often they raise/call/fold at each preflop node (open, vs open, vs 3-bet, vs 4-bet+,
limp, iso) and postflop per street (bet when checked to; vs small bet, big bet, raise).
A bet keeps the top f of their range (f = their observed bet frequency) plus a
"bluff floor"; a call keeps a band below their raising band; a check discounts the top.
The floor and the trap/check weights are learned from showdowns: where the shown hand
sat in my inferred range at each action (density inside vs outside the modelled band).
That turns Random into "range never narrows" and Potodds into "almost pure value".
The same response tables give fold/call/raise odds for my own bets, so EV of a raise
= fold% * pot + call% * equity-vs-calling-band payoff + raise% * best of fold/call.

## What the log showed (field bb/100)
- v1 baseline 161.5 (1000 pairs); v2 split 3-bet vs 4-bet responses 169.6; v3 more sizes
  and limp model 164.8 (noise).
- 3000 pairs, same decks: v4 per-street postflop stats 173.6; v5 showdown-learned bluff
  floor 184.8; v6 learned call/check bands 185.9; v7 replay final actions at showdown so
  river calls are learned 192.0; v8 modelled opponent betting after my OOP check 182.4
  (reverted); v10 = v7 + more MC samples and bucket-centred size adjustment 189.2.

## Submitted
v10. v7 and v10 are the same model within noise (the v7-v10 gap sits almost entirely in
TAG and solver, the two opponents that jumped in v7, so v7's peak looks partly lucky);
v10 has less Monte Carlo noise and a cleaner size model, and picking it avoids taking the max of
near-identical variants. 0 errors, 0 time-outs, ~2 ms/decision.

## Expectation on sealed decks
About 180-190. Gains come from per-opponent adaptation (fold-heavy opponents get 3-bet
and stolen relentlessly, stations get thin value), which does not depend on the dev decks.
Weakest spots: TAG/LAG/solver (~100); the one-step EV ignores later-street play.
