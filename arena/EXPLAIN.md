# The arena, explained

## What it is, in one breath
A coordinator reveals a poker variant nobody has prepared for. Claude agents, each in a fresh context with one strategy family, build a bot and get 12 backtests. Every backtest, hypothesis and submission is written to a hash-chained build log that outlives the agents. A second generation either reads that log or starts fresh. Then every bot is scored on decks drawn from a secret that was committed before any agent started.

## The expert ideas, and why each beat the simple version

**Duplicate dealing.** Each deck is played twice with the seats swapped. Card luck mostly cancels, so the noise per hand falls (in this lab from about 8 bb to about 5 bb per hand) and the hands needed to trust a result fall by more than half. Simple version: just play lots of hands. Duplicate gets the same certainty for a fraction of the hands. `pokerlab/lab/sandbox.py: two_table_duplicate`.

**Two tables.** If one bot object played both halves of a duplicate pair, it could remember the first deal. Real duplicate bridge uses two tables for the same reason. Each side here runs two separate bot instances. `test_two_tables_never_show_a_deck_twice`.

**Common random numbers.** Every bot meets each opponent on the same decks, so two bots can be compared pair by pair. The difference has much less noise than either score. `pokerlab/lab/score.py: paired_diff`. In finance this is comparing two managers over identical months.

**Commit and reveal.** The organiser draws a secret and publishes only its hash before anyone builds. The scoring seed is hash(secret, log head at the final freeze). Nobody can know the decks while building, and the organiser cannot shop for a flattering seed. `pokerlab/lab/seal.py`.

**Hash-chained log.** Each entry includes the previous entry's hash, as in git or a blockchain. Edit any past entry and `verify` names it. The log is the memory that outlives each agent, which is the "separate build log that sits outside" idea from Aidan's mock exam. `pokerlab/lab/ledger.py`.

**Luck allowance (selection bias).** Picking the best of k noisy backtests flatters the winner by about E[max of k normals] x its standard error. With 9 tries that is about 1.5 SE. This is the poker version of the deflated Sharpe ratio (Bailey and López de Prado). `score.py: expected_max_normal`.

**Holm correction.** Fifteen bots compared with one baseline means fifteen chances for a lucky "win". Holm adjusts the p-values so the chance of any false win stays under 5%.

**Held-out opponents.** Sealed decks stop memorising cards but not memorising opponents. One agent read the field bots' code and solved best responses to each. The held-out test, decided and logged before scoring, uses four opponents no agent practised against, including one that changes style every 150 hands, which is the market regime change in poker form.

**The gate.** Bots run in the judge's process, so the gate reads the syntax tree first: allowlisted imports, no files, no introspection, no dunder strings. 18 planted cheats test it, and three holes the agents themselves reported were closed before generation 2.

## Five hard interview questions

1. *Why poker and not chess?* Chess has almost no luck and Stockfish beats any agent, so it cannot test whether an edge is real. Poker has hidden information and variance, which is the problem a strategy lab exists to solve.
2. *Your sealed scores barely moved from the backtests. Is the sealed test pointless?* No. It shows that with duplicate scoring and thousands of pairs per opponent, there was little room for luck, and it proves it instead of assuming it. The real overfitting risk was to opponents, not cards, which is why the held-out test exists.
3. *Five pairs cannot prove the log helps. Why run it?* It is a first sign with an honest error bar. The design is the asset: rerun it with more seeds and more families and it becomes a real answer.
4. *Could an agent cheat?* Bots could not read files or the dealer (gate and tests). Agents could read files on the shared machine, but the scoring seed did not exist until the final freeze, so nothing on disk revealed it.
5. *How does this transfer to finance?* Strategy = bot, backtest = dev decks, live track record = sealed decks, regime change = held-out switcher, research log = ledger, the allocator's question = how many tries and how much survives.

## The lesson
A score means little without the number of tries behind it and data the builder could not see. Build the audit trail first, and the evaluation becomes something other people can trust.
