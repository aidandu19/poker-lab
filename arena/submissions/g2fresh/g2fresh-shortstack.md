# g2fresh-shortstack (submitted: bot_v8.py)

## Idea
Shallow-stack theory for 30bb / ante / pot-limit. Every preflop decision is
"equity of my class vs the opponent's estimated top-F range" from an offline
169 x 14 table (built from the repo's preflop equity matrix), with F learned
from the opponent's observed open / 3bet / 4bet / iso frequencies. Facing a
raise when the call leaves SPR under ~1.6, I use the all-in price (chips I
must still put in / final pot) instead of the immediate pot odds: get it in
or fold. Pot-size (max) raises with value to build the pot toward a
commitment SPR; min-raise steals only vs opponents who fold to opens; limp
the rest (the ante makes limping cheap). BB: value 3bet to pot, steal-3bet
range widens with measured fold-to-3bet. Postflop: equity vs the range by
sampling, SPR-based commit (raise/jam at low SPR with eq > 0.62), value
sizing by opponent fold rate, bluffs only vs measured folders.

## What the log showed (field bb/100)
- v1 137.0 (1000 pairs) baseline.
- v2 140.7: fixed a chicken-and-egg bug (fold-to-3bet prior too low, so
  steals never started and it never learned).
- v3 164.1 (1000) / 143.3 (2000): read how informative aggression is from
  showdowns (shown preflop percentile widens raise ranges; shown river
  strength scales the bet discount). Big gain vs Random.
- v5/v6 167.4 (1000) / 146.9 (2000): value-open range from equity vs the
  opponent's continuing range, tightened when they 3bet a lot. ~noise.
- v7 152.4 (2000): narrow the range when they call postflop bets (scaled by
  their fold-to-bet rate). +5.5, mostly vs the solver.
- v8 157.9 (2000): river-call calibration (predicted eq minus showdown
  result) as an extra discount facing bets. +5.5.
- v9 155.1 (2000): jam-over-3bet with learned fold equity. No gain (lost vs
  Maniac, who calls 4bets wide before f is learned); dropped.

## Expectation on sealed decks
2000-pair runs on the same decks are the fair comparison; 1000-pair numbers
ran ~20 high on the first decks. I expect roughly +140 to +155 on sealed
decks. Each step from v6 to v8 is only ~1 sigma, so the honest claim is
"v8 is at least as good as v6", not a sure +11. Weakest matchup is the
100bb solver (+15 to +40); strongest are Random, Station, Pot-odds.
Everything adaptive has priors, so early hands play a sensible default.
