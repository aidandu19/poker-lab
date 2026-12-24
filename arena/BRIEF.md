# Arena brief (24 Dec 2026)

**Ask (Aidan, voice):** a strategy lab where agents each backtest one strategy and a judge compares them, but around simulated poker or chess, positioned against the student competition he remembered (NVIDIA, a16z, Citadel). Coordinator, parallel agents with fresh context, and a build log that sits outside them.

**Competition found:** No Limit 2026, hosted by Sequoia, Citadel Securities and OpenAI. Teams of 1-2 students or recent grads got 60 minutes to build a bot for a variant they had not seen; bots played thousands of games over six rounds; regionals 6-12 Nov, SF final 15 Nov, a solo MIT entrant won $100k. NVIDIA and a16z involvement: not found. Official GitHub: not found (only entrants' repos). Sources: pokerbot.sequoiacap.com, The Tartan 15 Nov 2026, The Crimson 12 Nov 2026, Sequoia on X.

**Poker over chess:** chess has almost no luck and a free engine (Stockfish) any agent loses to, so it cannot ask the question that matters for a strategy lab: is a backtested edge real or lucky? Poker has hidden information and variance, and the repo already has an engine, a solver and duplicate scoring.

**Prior art:** Husky Hold'em Bench (NeurIPS 2025: LLMs write 6-max bots, tournament ranking); CATArena (arXiv 2510.26852: agents write strategies for hold'em, chess, gomoku, bridge over iterative rounds, learn from logs); MIT Pokerbots (yearly variant, engine on GitHub). Gap: none score on sealed, pre-committed decks, count the tries behind a result, or keep a tamper-evident log of how each bot was built. None test whether the log itself helps the next agent.

**Design decisions from the expert map**
- Because a track record is noise plus skill (manager selection), every result has a 95% band, and the luck allowance for picking the best of k tries is reported (Bailey and López de Prado's deflated Sharpe idea).
- Because duplicate dealing cancels card luck (computer poker competitions), every match is duplicate, and on two tables so no bot sees a deck twice.
- Because the organiser could shop for seeds, the scoring seed is commit-and-reveal: secret committed before any agent starts, mixed with the log head at the final freeze.
- Because bots run in-process, a gate reads the syntax tree first (allowlisted imports, no introspection); 18 planted cheats test it.
- Because many bots are compared to one baseline, Holm correction.
- Because Google found multi-agent setups help on parallel work and hurt on sequential work, agents work in parallel only on independent bots; one agent per bot.

**Scorecard:** gate stops 18/18 planted cheats (met); log chain verifies (met); sealed scores for every submission with bands; log-vs-fresh paired difference with a band (a tie is reported as a tie).
