# The arena, explained

## What it is, in one breath
A coordinator reveals a poker variant nobody has prepared for. Claude agents, each in a fresh context with one strategy family, build a bot and get 12 backtests. Every backtest, hypothesis and submission is written to a hash-chained build log that outlives the agents. A second generation either reads that log or starts fresh. Then every bot is scored on decks drawn from a secret that was committed before any agent started.

## The expert ideas, and why each beat the simple version

**Duplicate dealing.** Each deck is played twice with the seats swapped. Card luck mostly cancels, so the noise per hand falls (in this lab from about 8 bb to about 5 bb per hand) and the hands needed to trust a result fall by more than half. Simple version: just play lots of hands. Duplicate gets the same certainty for a fraction of the hands. `pokerlab/lab/sandbox.py: two_table_duplicate`.

**Two tables.** If one bot object played both halves of a duplicate pair, it could remember the first deal. Real duplicate bridge uses two tables for the same reason. Each side runs two separate bot instances, each loaded from its own copy of the module: the critic pass found that two instances sharing one module could pass notes through a module-level dict, so that was fixed and tested after scoring (an audit showed no submission used it). `test_two_tables_never_show_a_deck_twice`, `test_tables_share_no_module_state`.

**Common random numbers.** Every bot meets each opponent on the same decks, so two bots can be compared pair by pair. The difference has much less noise than either score. `pokerlab/lab/score.py: paired_diff`. In finance this is comparing two managers over identical months.

**Commit and reveal.** The organiser draws a secret and publishes only its hash before anyone builds. The scoring seed is hash(secret, log head at the final freeze). No builder can know the decks, and the organiser cannot swap the secret. Honest limit: the organiser holds the secret and chooses when to freeze, so it could in principle time the freeze; mixing in public randomness published after the freeze (a drand round named in entry 0) closes that. `pokerlab/lab/seal.py`.

**Hash-chained log.** Each entry includes the previous entry's hash, as in git or a blockchain. Edit any past entry and `verify` names it. The log is the memory that outlives each agent, which is the "separate build log that sits outside" idea from Aidan's mock exam. `pokerlab/lab/ledger.py`.

**Luck allowance (selection bias).** Picking the best of k noisy backtests flatters the winner by about E[max of k normals] x its standard error. With 9 tries that is about 1.5 SE. This is the poker version of the deflated Sharpe ratio (Bailey and López de Prado). `score.py: expected_max_normal`.

**Holm correction.** Fifteen bots compared with one baseline means fifteen chances for a lucky "win". Holm adjusts the p-values so the chance of any false win stays under 5%.

**Held-out opponents.** Sealed decks stop memorising cards but not memorising opponents. One agent read the field bots' code and solved best responses to each. The held-out test, decided and logged before scoring, uses four opponents no agent practised against, including one that changes style every 150 hands, which is the market regime change in poker form.

**The gate.** Bots run in the judge's process, so the gate reads the syntax tree first: allowlisted imports, no files, no introspection, no dunder strings. 18 planted cheats test it, and three holes the agents themselves reported were closed before generation 2.

## What the run found
1. **Memorising the field is not skill.** g2log-solver read the eight field bots' code and solved a best response to each. It won the main field (+309 bb/100), came 7th against four opponents it never saw, and finished last when the top six played each other (−200 on average). An allocator's version: a strategy fitted to a known market regime.
2. **The log helped, mostly by passing on the best bot.** Agents that read generation 1's log beat fresh agents with the same brief in 5 of 5 families, +81 ± 71 bb/100. Most of them started from the best generation-1 bot, and two did not beat it.
3. **Card luck was not the problem.** With duplicate scoring and 8,000 pairs per opponent, sealed scores were within about 12 of backtests (13 of 15 slightly higher). The risk was overfitting to opponents, which only the held-out test caught.
4. **A 10-line rule tied a solver.** Generation 1's game-theory agent scored +83, level with the pot-odds rule (+84). Equilibrium play leaves money on the table against weak fixed bots.

## Five hard interview questions

1. *Why poker and not chess?* Chess has almost no luck and Stockfish beats any agent, so it cannot test whether an edge is real. Poker has hidden information and variance, which is the problem a strategy lab exists to solve.
2. *Your sealed scores barely moved from the backtests. Is the sealed test pointless?* No. It shows that with duplicate scoring and thousands of pairs per opponent there was little room for card luck, and it proves it instead of assuming it. The real overfitting was to opponents, which the held-out test caught: the leaderboard winner fell to 7th.
3. *Five pairs cannot prove the log helps. Why run it?* It is a first sign with an honest error bar (t = 3.16 on 4 degrees of freedom, and the families share an ancestor). The design is the asset: three agents per arm, plus the best generation-1 bot as a second control, would turn it into a real answer.
4. *Could an agent cheat?* Bots could not read files or the dealer (gate and 18 cheat tests). Agents had a shell, so the 12-backtest budget was enforced by the command line and instructions, not a sandbox; the next version runs agents away from the engine. The scoring seed did not exist until the final freeze, so nothing on disk revealed it.
5. *How does this transfer to finance?* Strategy = bot, backtest = dev decks, live track record = sealed decks, regime change = held-out switcher, research log = ledger, the allocator's question = how many tries and how much survives.

## The lesson
A score means little without the number of tries behind it and data the builder could not see. Build the audit trail first, and the evaluation becomes something other people can trust.
