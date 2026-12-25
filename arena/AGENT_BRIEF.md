# Arena brief for strategy agents

You are one of several agents, each building one poker bot in a fixed budget.
The coordinator scores every submission later on **sealed decks nobody has seen**,
so a backtest score that came from luck or from tuning to the dev decks will shrink.
Build something that is genuinely better, not something that looks good on the dev decks.

## The game: Ante Up (revealed today, no prepared solver exists)
Heads-up hold'em with three twists:
- **30bb stacks** (3,000 chips; big blind 100, small blind 50). Stacks reset every hand.
- **0.5bb ante** from each player every hand (dead money: it does not count towards calling the blind).
  So the pot before any action is 250 chips, and the small blind must put in 50 more to call.
- **Pot-limit betting**: a raise can be at most the size of the pot after calling. No preflop shoves.
Seat 0 is the small blind and the button: acts first preflop, last after the flop.
Normal hand rankings, 52-card deck.

## Your seat
One Python file, `class Bot` with `act(self, view) -> Action` and an optional
`hand_over(self, record, seat)`. Start from `arena/template_bot.py`.
- `view` fields: seat, hole (two card ints), board, street (0-3), pot, to_call, committed (this street,
  per seat), stacks (behind, per seat), min_raise_to, max_raise_to (0 if no raise possible), history
  [(street, seat, kind, amount)], hand_id, rules, can_raise, pot_odds().
- Cards are ints 0..51: rank = c >> 2 (0 = deuce .. 12 = ace), suit = c & 3.
- `Action("f")` fold, `Action("c")` check/call, `Action("r", n)` raise or bet TO n chips this street
  (clamped to the legal range).
- Helpers in `pokerlab/lab/api.py`: `equity(view, samples)`, `ehs2(view)`, `river_strength(view)`,
  `preflop_percentile(view)`, `legal(view)`, `pot_size_raise_to(view, frac)`. You may also use
  `pokerlab.cards` (fast numba evaluator: `evaluate`, `eval_hand`, `equity_vs_random`, `hand_class`...).
- `hand_over` receives the hand record. The opponent's cards are `None` unless shown at showdown.
- Allowed imports: math, random, itertools, functools, collections, dataclasses, typing, bisect, heapq,
  statistics, numpy, pokerlab.cards, pokerlab.engine, pokerlab.lab.api. No files, no network, no
  getattr/eval/introspection, no strings containing double underscores. The gate rejects anything else.
- You may compute tables offline with your own scripts in your work folder and paste them into the bot
  as literals (file must stay under 200 KB). Import must take under 30 s.
- Speed: a time bank of about 8 ms per decision on average. Aim for 2 ms or less: the machine is shared.
- You play each opponent in **duplicate on two tables**: every deck is dealt twice with seats swapped,
  and each table has its own copy of your bot, so memory across hands is fine but you never see a deck twice.

## The field (your score is the average bb/100 against these eight)
Random, Calling station, Maniac, Nit, TAG, LAG (style bots), Pot-odds rule (calls when equity beats
pot odds), and a 100bb no-limit CFR solver playing out of its depth. You can read their code in
`pokerlab/lab/baselines.py` and `pokerlab/agents/styles.py`.

## How to work
Run from the repo root `/home/claude/poker-lab`:

    python -m pokerlab.lab backtest --agent YOUR_ID --bot PATH --hypothesis "what this try tests, and what result would prove it wrong" [--pairs 1000]
    python -m pokerlab.lab submit --agent YOUR_ID --bot PATH --notes PATH_TO_NOTES.md

- **Budget: 12 backtests.** Every backtest, including gate failures, is written to the shared build log
  with your hypothesis. Up to 3,000 pairs per opponent. At 1,000 pairs the 95% band on the field score is
  roughly ±15 bb/100, so small differences between your tries are mostly noise. Plan for that.
- Use your own quick scripts in your work folder for unit checks, but do not run your own large
  simulations against the field: the backtest command is the budget. (Small self-tests of a few hundred
  hands to check the code runs are fine.)
- Submit exactly once. NOTES.md (under 400 words): the idea, what you tried, what the log showed,
  what you expect on sealed decks and why.
- Work only in your own folder `arena/work/YOUR_ID/`. Do not open other agents' folders or submissions,
  and do not read the build log (`arena/ledger.jsonl`, `python -m pokerlab.lab log`) unless your
  instructions below say you may. Never edit the ledger. Do not change any file outside your folder.
