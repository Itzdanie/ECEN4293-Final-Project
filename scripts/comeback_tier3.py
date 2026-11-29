"""Fnatic's map-win chance before every round of the Champions 2025 grand final
on Abyss (Fnatic vs NRG, Fnatic down 1-11 at halftime, won 15-13), from Tier 1
and from Tier 3 run on the real state in the data (run from the repo root):

    python scripts/comeback_tier3.py

Team A = FNATIC, who started on attack. The Tier 3 state entering each round
comes from data/raw/rounds_combined.csv:
- credits at the buy phase = spent + bank (atk/def columns, matched by team)
- survivors = 5 - the other team's kills last round, clipped to 0-5
  (0 entering a pistol or overtime round)
- loss streaks replayed from the round winners, capped at 3; a pistol loss
  sets the streak to 1
Ults are left out: the ult export has only one team's rows for this match.
Result on 2026-11-29 (N = 100,000, seed 0): Tier 1 0.086% at 1-11 and 0.53%
at 6-12; Tier 3 3.8% at 6-12 (95% CI 3.7-3.9%).
"""

import pandas as pd

from winprob.predict import predict_tier1, predict_tier3

MATCH = "vlr-542272-233480"
TEAM_A, TEAM_B = "FNATIC", "NRG"

rounds = pd.read_csv("data/raw/rounds_combined.csv", dtype={"patch": str})
m = rounds[rounds.match_id == MATCH].sort_values("round")

score = {TEAM_A: 0, TEAM_B: 0}
streak = {TEAM_A: 0, TEAM_B: 0}
survivors = {TEAM_A: 0, TEAM_B: 0}

print("round  score  credits A  credits B  surv A  surv B  Tier 1 %  Tier 3 %  (95% CI)")
for row in m.itertuples():
    credits = {row.atk_team: row.atk_spent + row.atk_bank, row.def_team: row.def_spent + row.def_bank}
    kills = {row.atk_team: row.atk_kills, row.def_team: row.def_kills}
    if row.round in (1, 13) or row.round >= 25:
        survivors = {TEAM_A: 0, TEAM_B: 0}
    sa, sb = score[TEAM_A], score[TEAM_B]

    t1 = predict_tier1(sa, sb, a_started="atk", map_name="abyss").exact.p_a
    t3 = predict_tier3(
        sa, sb, credits[TEAM_A], credits[TEAM_B],
        streak_a=streak[TEAM_A], streak_b=streak[TEAM_B],
        survivors_a=survivors[TEAM_A], survivors_b=survivors[TEAM_B],
        a_started="atk", map_name="abyss", n=100_000, seed=0,
    ).monte_carlo
    print(
        f"{row.round:5d}  {sa:2d}-{sb:<2d}  {credits[TEAM_A]:9.0f}  {credits[TEAM_B]:9.0f}  "
        f"{survivors[TEAM_A]:6d}  {survivors[TEAM_B]:6d}  {100 * t1:8.3f}  {100 * t3.p_a:8.3f}  "
        f"({100 * t3.ci[0]:.2f}-{100 * t3.ci[1]:.2f})"
    )

    winner = row.winner
    loser = TEAM_B if winner == TEAM_A else TEAM_A
    score[winner] += 1
    streak[winner] = 0
    streak[loser] = 1 if row.round in (1, 13) else min(streak[loser] + 1, 3)
    survivors[winner] = max(0, min(5, 5 - int(kills[loser])))
    survivors[loser] = max(0, min(5, 5 - int(kills[winner])))
