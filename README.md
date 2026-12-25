# Poker Lab

## New: the Arena (Dec 2026)

**Claude agents build poker bots for a variant none has seen, every try goes into a hash-chained build log, and the bots are scored on sealed decks and against opponents nobody studied.**

Modelled on No Limit 2026 (Sequoia, Citadel Securities and OpenAI: student teams, 60 minutes, an unseen variant). Page: `site/arena.html`. How it works and what it found: [arena/EXPLAIN.md](arena/EXPLAIN.md). Rounds: [arena/ROUNDS.md](arena/ROUNDS.md).

| Finding | Number |
|---|---|
| Leaderboard winner on sealed decks | g2log-solver +309 bb/100 (solved best responses to the readable field bots) |
| Same bot against 4 held-out opponents | 7th of 15, +135 |
| Same bot at the final table of the top 6 | last, −200 average |
| Agents that read the previous generation's log vs fresh agents | 5 of 5 families ahead, +81 ± 71 bb/100 (t = 3.16, 4 df; most forked the best g1 bot) |
| Backtest to sealed change | 13 of 15 slightly up (avg +5.9): little room for card luck with duplicate scoring |
| Gate | 18 planted cheats stopped; 4 holes reported by agents or the critic, all closed |

```bash
python -m pokerlab.lab verify                       # check the build log's hash chain
python -m pokerlab.lab log --agent g2log-solver     # every try, with the hypothesis logged before it
python scripts/build_arena_site.py                  # rebuild site/data/arena.json
```

---

**Live site: [aidandu19.github.io/poker-lab](https://aidandu19.github.io/poker-lab/)**: animated hand replays, the league tearsheet, the strategy explorer and the LLM audit.

![Poker Lab launch film](docs/media/launch.gif)

*55-second launch film with sound: [docs/media/launch.mp4](docs/media/launch.mp4)*

*78-second site walkthrough, including the live LLM agent results: [docs/media/walkthrough.mp4](docs/media/walkthrough.mp4)*

## Why I built it

Allocators ask the same question of every fund manager: is this a real edge, or a lucky run?
Poker makes that measurable. Every hand is a return and every bot is a manager, so you can
watch a record turn from noise into evidence and see how much capital an edge needs to survive
its own variance.

**A heads-up no-limit hold'em lab that measures poker bots the way an allocator measures managers.**

Seven bots play 1.05 million hands of duplicate poker. A counterfactual-regret (CFR) solver, five
style archetypes, an opponent-modelling exploiter and an LLM agent all play through one engine.
The bots are the test bed. The questions are the ones an allocator asks about a track record:

1. **Is the edge real?** Win rates come with 95% confidence intervals, plus the number of hands
   needed before the interval clears zero. That is the track-record-length problem in fund
   selection, and duplicate dealing is the variance-reduction trick that shortens it.
2. **What capital does the edge need?** Risk of ruin, the bankroll for a 5% or 1% ruin
   probability, drawdown distributions and bootstrapped bankroll paths for every bot.
3. **Robust or exploitative?** The solver beats every opponent head to head but makes less
   against the field than a bot that preys on weak players. It is the same trade-off as a
   steady low-beta manager against a high-return strategy whose returns depend on finding mistakes.
4. **Do an agent's stated reasons match its actions?** The LLM agent gives an equity estimate and
   an explanation with each move. The lab checks both against the maths.

Simulation and research only: no real-money play, no poker-site connections or scraping.

## Results (this run)

| Bot | bb/100 vs field | ±95% | Hands to prove (plain / duplicate) | Bankroll for 5% ruin |
|---|---:|---:|---:|---:|
| Exploiter | +112.7 | 6.4 | 1,744 / 983 | 8 buy-ins |
| TAG | +72.8 | 5.2 | 2,608 / 1,520 | 7 buy-ins |
| Solver (CFR) | +45.9 | 5.7 | 6,302 / 4,567 | 11 buy-ins |
| LAG | +43.4 | 6.2 | 12,843 / 6,164 | 22 buy-ins |
| Nit | +39.0 | 3.8 | 3,502 / 2,847 | 5 buy-ins |
| Maniac | −155.3 | 10.0 | | ruin certain |
| Calling station | −158.4 | 6.3 | | ruin certain |

- The **solver wins every head-to-head matchup**: +10.6 ± 7.6 vs Nit, +12.3 ± 11.2 vs TAG,
  +16.4 ± 10.4 vs the Exploiter, +49 vs LAG, +70 vs Calling station and +117 vs Maniac (bb/100).
  The closest margins are within a few bb/100 of their noise.
- **Exploitability falls as training runs.** A best response trained inside the abstraction wins
  5,311 mbb/hand against the 100k-iteration policy and 158 against the final 128.7M-iteration
  policy. A uniformly random strategy gives up 11,375. These are lower bounds: a stronger
  adversary could win more.
- **Push/fold is solved exactly.** Exploitability falls below 0.01 mbb/hand. At 10bb the button
  shoves 58% of hands and the big blind calls 37%, in line with published Nash charts.

## How it works

| Piece | File | Notes |
|---|---|---|
| Hand evaluator | `pokerlab/cards.py` | Numba 7-card evaluator, checked against eval7; exact river strength, EHS² |
| Engine | `pokerlab/engine.py` | Heads-up NLHE, min-raise rules, all-ins, full hand records for replay |
| Push/fold solver | `pokerlab/solver/pushfold.py` | CFR+ on the 169-class shove/fold game, exact best response |
| Abstraction | `pokerlab/solver/tree.py`, `abstraction.py` | 27.7k-node betting tree, 169 preflop classes, 50 EHS² buckets per street |
| MCCFR | `pokerlab/solver/mccfr.py` | External sampling, regret-matching+, linear averaging; about 100k iterations/s on 4 cores |
| Exploitability | `pokerlab/solver/best_response.py` | Trained best response vs the frozen policy (lower bound); EV by action via rollouts |
| Agents | `pokerlab/agents/` | Solver (pseudo-harmonic bet translation), style archetypes, exploiter (Beta-prior reads), LLM agent |
| Arena | `pokerlab/arena.py` | Duplicate matches, CIs, hands-to-significance, risk of ruin, bootstrapped paths |
| Site | `site/index.html` | Animated table replay, tearsheet, skill-vs-luck, bankroll fans, range explorer, convergence |

## Run it

```bash
pip install -e ".[dev,llm]"
pytest                                        # engine, evaluator, solver, arena, LLM plumbing
python scripts/train_hunl.py --minutes 25     # deal library + MCCFR (writes data/hunl_policy.npz)
python scripts/run_league.py --pairs 25000    # duplicate round robin -> site/data/
python scripts/build_strategy.py              # push/fold, solver charts, exploitability curve
python scripts/run_llm.py --pairs 50          # LLM agent (needs `ant auth login` or ANTHROPIC_API_KEY)
python -m http.server -d site                 # open http://localhost:8000
```

## Prior art and what's different

This project builds on CFR and CFR+ from the University of Alberta Computer Poker Research Group,
Libratus and Pluribus from CMU, and Ganzfried and Sandholm's action translation. Related work:
the [GTO Wizard benchmark](https://arxiv.org/html/2603.23660), where frontier LLMs lose 16 to 20
bb/100 to a strong solver; [Husky Hold'em](https://neurips.cc/virtual/2025/122372), where LLMs
write bots; and student competitions such as MIT Pokerbots and the 2026 No Limit tournament run
by OpenAI, Sequoia and Citadel Securities. Strong open-source solvers already exist. This repo
doesn't compete on solver strength. It asks how you would tell, and size, a real edge.

## Limits

- The solver plays an abstract game, so its strength is bounded by that abstraction. The
  exploitability figure is a lower bound measured inside the abstraction.
- The style bots are parametric archetypes from public strategy writing. They don't imitate any
  real player.
- Bankroll and ruin figures use the diffusion approximation and resampled results. Real
  opponents adapt, and the bot field here doesn't.
