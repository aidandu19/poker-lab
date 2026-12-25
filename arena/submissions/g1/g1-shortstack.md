# g1-shortstack: shallow-stack commitment bot (submitted: bot_v8.py)

## Idea
Ante Up is a 30bb, pot-limit, ante game, so the pot is 2.5bb before anyone acts and the
biggest preflop raises are small: 4bb open, about 13bb 3-bet, then a 4-bet is all in.
- **Preflop:** pot-sized opens. The SB opening range widens with the BB's learned
  fold-to-open rate: the antes make a 4bb steal break even at about 54% folds. Junk is
  folded rather than limped when the BB isolates limps often. We 3-bet pot for value. We
  also 3-bet to steal when the opener's learned fold-to-3-bet rate passes the ~62% break-even.
  Facing a 3-bet or 4-bet, the SPR is under 1, so the hand is priced as an all-in: shove or
  call if equity against the opponent's range beats stack / final pot.
- **Range model:** count the opponent's fold, call and raise choices at each preflop spot,
  and read each action as a slice of the percentile ranking. Postflop equity is Monte Carlo
  against that range. When the opponent bets, combos that hit the board stay in at full
  weight and air is down-weighted. The air weight is learned from showdowns.
- **Postflop SPR rules:** at SPR <= 1.3, bet pot with any hand ahead of the range. Above
  that, the value threshold scales with the opponent's fold-to-bet rate. Facing a bet, if a
  call leaves under one pot behind, we are committed: price the call as the whole stack and
  shove first when clearly ahead.

## Log (1000 pairs unless noted)
v1 +87 (equity vs a random hand) -> v2 +107 (range equity) -> v3 +97 (fixed bet-conditioning,
overfolded vs Random) -> v4 +111 (conditioning learned from showdowns) -> v5 +118 (adaptive
open/iso/value thresholds) -> v6 +123 (3-bet steals) -> v7 +128 (steeper steal rule) ->
v8 +126 (stack-off pricing, limp-fold) -> v9 +124 (geometric sizing; LAG dropped, dropped it).
At 3000 pairs on the same decks: v7 +116.3, v8 +126.4 (±8). v8 was equal or better against
every opponent, gaining most vs Random, Maniac and the solver, so I submit v8.

## Expectation on sealed decks
About +105 to +120. The 1000-pair steps after v5 were each within noise, and I chose among
versions on the dev decks, which adds a few points of upward bias. Nothing is tuned to
particular cards. All adaptation runs on frequencies learned during play, so it should
carry over to new decks. The weakest matchups are TAG and the solver (+15 to +50). Most of
the score comes from Random, the Calling station and the Pot-odds rule.
