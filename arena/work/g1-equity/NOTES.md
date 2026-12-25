# g1-equity: an EV bot built on equity against a range, pot odds and MDF

## The idea
Every decision compares chip EVs, measured against folding now. Folding is worth 0. Calling is worth equity x final pot minus the price. A bet or raise of 0.5, 0.75 or 1.0 pot (pot-limit) is worth fold% x pot + call% x (equity against the part of the range that calls x pot minus the price). The equity is taken **against the opponent's estimated range**, not against a random hand:
- Preflop the range is a percentile band. Each opponent action narrows it, using that opponent's observed raise/call/fold frequencies at that node. Equity comes from an offline table of each of the 169 classes against the top x% of hands.
- Postflop the range is a weight on each of the 1326 combos, scored by made-hand rank with floors for flush and straight draws. A bet keeps the top min(f, 35%) as value plus a uniform bluff share (f-35%)/65%. A check down-weights strong hands. A call keeps the top share that the opponent calls with. Equity uses 220 Monte Carlo samples drawn from the weighted range, and is exact on the river.
- Fold-to-bet frequencies are learned per street, size bucket, context (facing a bet or a raise, already called a street, how many times we have bet this hand), backing off to coarser keys. The prior is the minimum-defence fold rate s/(1+s), so bluffs start at break-even and get used only once the data says an opponent overfolds.
- Out of position, a check is valued by modelling the opponent's betting range and our best reply to it (fold, call or check-raise).
- Showdowns calibrate how much an opponent's actions say about its cards. This shrinks Random's ranges toward uniform.

## Log (field score, bb/100)
v1 187 -> v2 192 (cap on off-band weight; draws) -> v3 191 (fold-rate contexts) -> v4 215 (check-EV model + informativeness) -> v5 208 (strength-dependent realisation) -> v6 196 (extra 1/3-pot size). All of these ran at 1000 pairs (±15). At 3000 pairs (±9): v7 211 (v4 + fold rates keyed by our aggression count), v8 204 (v7 + strength-dependent realisation; Random fell about 60, TAG/LAG rose about 20 in both trials).

**Submitted: v7.** It had the best 3000-pair result, and every change in it is a modelling fix rather than a tuned constant. v4's 215 is inside v7's noise band.

## Expectation on sealed decks
About +190 to +210. Nothing is fitted to the dev decks: the constants are round, and everything else is learned online from each opponent. The weakest matchups are Nit (~+108) and the 100bb solver (+63 to +125, the noisiest). If sealed matches are much shorter than 3000 hands, expect less because the opponent stats will have less time to learn.
