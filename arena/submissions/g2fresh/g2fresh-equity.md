# g2fresh-equity: equity against a modelled range, then one-step EV

**Idea.** Every decision is "my equity against the hands this opponent actually holds here", not against a random hand.
- Preflop: the opponent's range is a percentile band. Each of their actions narrows it using the frequencies we have seen from this opponent at that point. Equity against a band comes from an offline 169-class by range-width table pasted into the bot. Actions are chosen by EV over fold, call and raise branches; at 30bb a called 3-bet counts as all-in.
- Postflop: 80 combos are sampled from the preflop band. Each is weighted by the likelihood of the opponent's postflop actions under a threshold model: bet or continue when equity-vs-random is above a cut set by their observed per-street bet, raise and continue rates. Each combo is then rolled out against my hand.
- **Informativeness (lambda):** at showdown, compare how strong their bet and call hands are with their check hands. That gap mixes the threshold model with a flat one. Random's bets get called down; the Pot-odds bot's are respected.
- Bets and raises: EV over a size menu (33/50/75/100% pot, about 60% pot raises, all-in when the stack-to-pot ratio is tiny). Fold equity and equity-when-called come from the same weighted range, and depend on the size through the price the caller is offered. Their re-raise is modelled too.
- Equity realisation is lower for weak hands and out of position.
- MDF guard: if we fold more often than 1 - MDF + 5% against weakly informative bettors, we lower the calling bar.

**Log (field, 1000 pairs unless noted):** v1 154.9, v2 159.7, v3 149.1, v4 154.6, v5 165.9, v6 168.7, v7 177.0, v8 165.6, v8 at 3000 pairs **165.5 ± 8.8**.
The only change clearly above noise was lambda: Random went from about +200 to about +430 (v5). The solver drifted down across the dev runs (69 down to 0). Fresh-deck duplicate self-tests of v2, v4, v6 and v8 all gave about +45 to +58, so I treat that drift as dev-deck noise.

**Submitted v8.** It scored 165.5 ± 8.8 over 3000 pairs, every opponent positive. v7's 177 is within noise of it.

**Sealed-deck expectation:** about +150 to +170. Parameters are priors that adapt per opponent, not tuned to dev decks. Weakest matchups are the solver and LAG (+50 to +60).
