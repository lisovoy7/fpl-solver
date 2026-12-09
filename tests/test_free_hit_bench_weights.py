"""Tests for Free Hit bench cover weights (5% bench GK, 10% top-2 outfield subs)."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fpl.free_hit import (  # noqa: E402
    FH_BENCH_GK_WEIGHT,
    FH_BENCH_TOP2_OUTFIELD_WEIGHT,
    _solve_free_hit_milp,
)


def _make_pool() -> pd.DataFrame:
    """Build a synthetic 1-GW pool with clear starters, playing subs, and 0-xP fodder."""
    rows = []
    pid = 1

    # 1 star GK + 1 playing £4.5m backup GK + 1 0-xP £3.9m fodder GK
    rows.append({"element": pid, "name": "StarGK", "position": "GK", "player_team_id": 1, "value": 55, "predicted_points": 5.5}); pid += 1
    rows.append({"element": pid, "name": "PlayBackupGK", "position": "GK", "player_team_id": 2, "value": 45, "predicted_points": 3.5}); pid += 1
    rows.append({"element": pid, "name": "FodderGK", "position": "GK", "player_team_id": 3, "value": 39, "predicted_points": 0.0}); pid += 1

    # 3 starting DEFs + 2 playing £4.5m backup DEFs + 2 0-xP £3.9m fodder DEFs
    for i in range(3):
        rows.append({"element": pid, "name": f"StarDEF{i+1}", "position": "DEF", "player_team_id": 4 + i, "value": 60, "predicted_points": 6.0}); pid += 1
    for i in range(2):
        rows.append({"element": pid, "name": f"PlaySubDEF{i+1}", "position": "DEF", "player_team_id": 7 + i, "value": 45, "predicted_points": 4.0}); pid += 1
    for i in range(2):
        rows.append({"element": pid, "name": f"FodderDEF{i+1}", "position": "DEF", "player_team_id": 9 + i, "value": 39, "predicted_points": 0.0}); pid += 1

    # 4 starting MIDs + 1 playing £4.5m backup MID + 2 0-xP £4.4m fodder MIDs
    for i in range(4):
        rows.append({"element": pid, "name": f"StarMID{i+1}", "position": "MID", "player_team_id": 11 + i, "value": 80, "predicted_points": 7.5}); pid += 1
    rows.append({"element": pid, "name": "PlaySubMID1", "position": "MID", "player_team_id": 15, "value": 45, "predicted_points": 4.2}); pid += 1
    for i in range(2):
        rows.append({"element": pid, "name": f"FodderMID{i+1}", "position": "MID", "player_team_id": 16 + i, "value": 44, "predicted_points": 0.0}); pid += 1

    # 3 starting FWDs + 1 0-xP £4.4m fodder FWD
    for i in range(3):
        rows.append({"element": pid, "name": f"StarFWD{i+1}", "position": "FWD", "player_team_id": 18 + (i % 3), "value": 85, "predicted_points": 8.0}); pid += 1
    rows.append({"element": pid, "name": "FodderFWD1", "position": "FWD", "player_team_id": 20, "value": 44, "predicted_points": 0.0}); pid += 1

    return pd.DataFrame(rows)


def test_free_hit_bench_weights_pick_playing_gk_and_top2_subs():
    assert FH_BENCH_GK_WEIGHT == 0.05
    assert FH_BENCH_TOP2_OUTFIELD_WEIGHT == 0.10

    pool = _make_pool()
    # Budget comfortably fits all 11 stars (855) + PlayBackupGK (45) + 2 PlaySubs (90) + 1 Fodder (39) = 1029
    sol = _solve_free_hit_milp(pool, budget=1030, forced_players=[], gw=15)
    assert sol["status"] == "Optimal"

    bench_gk = [p for p in sol["squad_details"]["GK"] if not p["is_starter"]]
    assert len(bench_gk) == 1
    assert bench_gk[0]["name"] == "PlayBackupGK"

    bench_outfield = sorted(
        [
            p
            for pos in ["DEF", "MID", "FWD"]
            for p in sol["squad_details"][pos]
            if not p["is_starter"]
        ],
        key=lambda p: p["points"],
        reverse=True,
    )
    assert len(bench_outfield) == 3
    # Top 2 outfield subs are real playing backups; 3rd slot does not waste money
    assert bench_outfield[0]["points"] >= 4.0
    assert bench_outfield[1]["points"] >= 4.0


def test_free_hit_reported_total_points_excludes_bench_weights():
    pool = _make_pool()
    sol = _solve_free_hit_milp(pool, budget=1030, forced_players=[], gw=15)
    assert sol["status"] == "Optimal"

    starters = [
        p
        for pos in ["GK", "DEF", "MID", "FWD"]
        for p in sol["squad_details"][pos]
        if p["is_starter"]
    ]
    captain = next(p for p in starters if p["is_captain"])
    expected_xi_plus_c = sum(p["points"] for p in starters) + captain["points"]
    assert abs(sol["total_points"] - expected_xi_plus_c) < 1e-6
