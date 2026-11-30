# ECEN4293-Final-Project
Valorant Map Win-Probability Engine

Final project for ECEN 4293, Numerical Methods for Python, Oklahoma State University.


## Setup

```bash
python -m venv .venv
.venv/Scripts/activate   # .venv/bin/activate on macOS/Linux
pip install -e ".[dev,ui]"   # drop ",ui" if you don't need the web UI
```

## Web UI

```bash
winprob ui                   # opens the app in your browser (http://localhost:8501)
winprob ui --port 8600       # pick a different port
```

The UI runs the same engine as the commands below. The **Game state** tab takes a
game state (score, side, map, buy types or credits, agents and ready ults) and
shows each team's win probability for Tier 1, 2 or 3. The **Match history** tab loads a
match from `data/raw/` and plots the win probability after every round. The
`ui` extra installs Streamlit (1.67 or newer).

## Data

All data comes from [chiro.gg](https://chiro.gg), which builds it from
[vlr.gg](https://www.vlr.gg) match pages. It is not committed to this repo
(the two biggest files are about 0.7 GB and 1 GB). To use your own copy,
download the files below from chiro.gg and save them in `data/raw/` with
these exact names. A newer download works the same way: replace the file,
keep the name.

**You don't need any of it to run `predict`, `solve`, `converge`, the UI's
Game state tab or the tests.** The fitted coefficients are built into the code
and the tests use the small files in `tests/fixtures/`. The raw data is only
needed to refit the model or look at real matches (`winprob fit`,
`winprob match`, the UI's Match history tab and the scripts in `scripts/` that read it).

### Round-level exports (one row per map, round or player)

| File | One row per | Coverage in our copy | Used for |
|---|---|---|---|
| `maps_combined.csv` | map | 194,423 maps, 2020-12-26 to 2026-11-10 | scoreline checks, team and starting side per map |
| `rounds_combined.csv` | round | 3,760,457 rounds, 2021-01-30 to 2026-11-10 | round winners, credits spent and banked, kills, plants: the core dataset |
| `buys_combined.csv` | player per round | 6,431,930 rows, 2026-01-02 to 2026-11-10 (Patch 12.00 on) | each player's gun and armor, which give team loadout and buy type |
| `ult_ready_spent_filtered.csv` | player per round | 857,053 rows | whether each player's ult was ready and used; fits the ult effects |

All four join on `match_id`, which identifies one map (e.g. `vlr-542272-233480`).

### Summary tables (from chiro.gg's economy and ultimates analysis)

Pre-aggregated by chiro.gg over VCT league and international matches, the
12 months before download, all maps. chiro.gg hides any figure under 200
rounds. These set and check parameters; they aren't used to fit anything.

| File | What it holds | Used for |
|---|---|---|
| `economy_buy_matchups.csv` | round win rate for each pair of buy types (Eco / Semi-eco / Semi-buy / Full buy) | Tier 2's round-win table; checking our buy-type cutoffs |
| `economy_guns.csv` | price and win rate of every gun | the gun price table |
| `economy_archetypes.csv` | win rates for team weapon mixes | background for the report |
| `ult_per_round_by_agent.csv` | per agent: how often the ult is ready and used, rounds to charge, win-rate lift | ult charge speed and use rate in Tier 3 |

### Filters applied

- **Model fit (`winprob fit`):** `league` and `international` tiers only, Patch
  12.00 or later (January 2026, the start of `buys_combined.csv`), regulation
  gun rounds only (no pistol rounds 1 and 13, no overtime), and only rounds
  with `recorded == 1` (VLR has the event log). That leaves 22,861 rounds.
- **Ult fit:** the same, minus rounds 12 and 24, where the export shows every
  ult as not ready (an export error), leaving 17,770 rounds.

## Usage

After `pip install -e ".[dev]"` the `winprob` command is available (or use `python -m winprob`).

```bash
# win probability from a game state; Tier 2 (buy type + loss streak) is the default
winprob predict --score 5-7                      # pistol round next, so no buy types needed
winprob predict --score 6-5 --buy-a "Full buy" --buy-b Eco --streak-b 1 --compare
winprob predict --tier 1 --score 5-7             # score and side only; ignores the economy
winprob predict --tier 3 --score 5-5 --bank-a 19000 --bank-b 19000     --agents-a chamber,sova,neon,jett,omen --ready-a chamber --map haven

# round-win rate team A needs to reach a target win probability (bisection or secant)
winprob solve --score 3-8 --target 0.5 --method secant

# Monte Carlo error vs N: prints the log-log slope, saves a plot
winprob converge --out convergence.png

# fit the round-win logistic model on the pro data in data/raw/
winprob fit

# one match: win probability after each round, plot, and a round-by-round step-through
winprob match vlr-100001-84408 --out match.png --step
```

Impossible states (a score past the win condition, negative or over-cap credits,
more than 5 ults, ...) are rejected with an explanation and exit code 2.

## Tests

```bash
pytest
```

## Acknowledgments

- Match, round, buy and ultimate data, plus the economy and ultimates summary
  tables, come from [chiro.gg](https://chiro.gg), which builds them from
  [vlr.gg](https://www.vlr.gg) match pages.
- The agent icons in `src/winprob/ui/assets/agents/` come from
  [valorant-api.com](https://valorant-api.com).
- Valorant and all of its art, including the agent and map images used in
  the app and the presentation, are the property of Riot Games. This project
  isn't endorsed by or affiliated with Riot Games.
- I wrote this README with AI and reviewed it, but it may still contain mistakes. 
  Don't assume everything in it is correct.
