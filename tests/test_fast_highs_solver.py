"""Tests for the fast exact HiGHS solver backend and parallel Supabase pagination.

Runnable via pytest or directly:
    python tests/test_fast_highs_solver.py
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pulp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fpl import api as fpl_api  # noqa: E402
from fpl.free_hit import calculate_free_hit_benefits_for_horizon  # noqa: E402
from fpl.scenario_runner import build_solver, solve_scenarios  # noqa: E402


def _make_large_pool_ctx(num_players: int = 80, horizon: int = 6, sub_probability: float = 0.0) -> dict:
    """Build a synthetic >65-player, multi-GW fixture exercising kernel decomposition."""
    # Ensure plenty of players per position across 20 clubs
    pos_cycle = ["GK"] * 10 + ["DEF"] * 26 + ["MID"] * 28 + ["FWD"] * (num_players - 64)
    gw_rows = []
    pred_rows = []
    for idx in range(num_players):
        pid = idx + 1
        pos = pos_cycle[idx]
        club = (idx % 20) + 1
        price = 40 + (idx % 12) * 5
        gw_rows.append({
            "element": pid,
            "GW": 15,
            "name": f"P{pid}",
            "position": pos,
            "value": price,
            "team": club,
        })
        for g_off in range(horizon):
            gw = 16 + g_off
            # Vary points by player and gameweek so transfers, WC, and BB all have clear incentives
            base_xp = 2.5 + ((pid * 7 + gw * 3) % 13) * 0.45
            if g_off >= 2 and pid > 40:
                base_xp += 1.8
            pred_rows.append({
                "element": pid,
                "event": gw,
                "predicted_points": round(base_xp, 2),
                "name": f"P{pid}",
                "position": pos,
                "player_team_id": club,
            })

    # Legal initial 15-man squad (2 GK, 5 DEF, 5 MID, 3 FWD, max 3/club)
    initial_squad = [1, 2, 11, 12, 13, 14, 15, 37, 38, 39, 40, 41, 65, 66, 67]
    return {
        "horizon": horizon,
        "budget": 1000,
        "start_gw": 16,
        "points_multiplier": None,
        "forced_lineup": None,
        "forced_bench": None,
        "forced_squad": None,
        "forced_captain": None,
        "forced_vice_captain": None,
        "forced_formation": None,
        "non_playing": None,
        "banned_players": [],
        "no_transfer_gws": [],
        "rolled_transfers": [],
        "first_gw_penalty": -1,
        "future_gw_penalty": 0.0,
        "round_trip_penalty": -2.5,
        "wasted_5ft_penalty": -3.0,
        "hit_xp_threshold": 2.0,
        "sub_probability": sub_probability,
        "predictions": pd.DataFrame(pred_rows),
        "gw_data": pd.DataFrame(gw_rows),
        "watchlist": list(range(1, num_players + 1)),
        "current_squad": initial_squad,
        "free_transfers": 1,
        "wildcard_first_half": 0,
        "wildcard_second_half": 1,
        "bench_boost_first_half": 0,
        "bench_boost_second_half": 1,
        "time_limit": 30,
        "solver_name": "HIGHS",
        "mip_gap": 0.001,
        "bank": 50,
        "selling_discounts": {},
        "player_clubs": {i + 1: (i % 20) + 1 for i in range(num_players)},
        "club_gameweeks": {c: set(range(16, 16 + horizon)) for c in range(1, 21)},
        "wildcard_rate": 2.5,
    }


def test_fast_highs_matches_exact_global_optimum_with_wc_and_bb() -> None:
    """Kernel + LP-bound solver must match the exact global MIP optimum on >65 players."""
    for sub_prob in (0.0, 0.1):
        ctx = _make_large_pool_ctx(num_players=80, horizon=5, sub_probability=sub_prob)
        scenario = {
            "name": "No FH",
            "free_hit_gws": [],
            "bench_boost_gw": -1,
            "triple_captain_gw": -1,
            "force_wildcard_gw": None,
        }

        # Reference solve via baseline PuLP HiGHS directly
        ref = build_solver(scenario, ctx)
        ref.build_model()
        ref.prob.solve(pulp.HiGHS(msg=0, timeLimit=60, gapRel=0.0001, threads=1))
        ref_sol = ref.extract_solution()

        # Fast exact solve via FPLSolver.solve(solver_name='HIGHS')
        fast = build_solver(scenario, ctx)
        fast.build_model()
        assert fast.solve(time_limit=30, mip_gap=0.001)
        assert fast.proven_optimal is True
        fast_sol = fast.extract_solution()

        diff = abs(fast_sol["objective_value"] - ref_sol["objective_value"])
        assert diff <= 0.5, (
            f"sub_prob={sub_prob}: fast={fast_sol['objective_value']:.2f} vs "
            f"ref={ref_sol['objective_value']:.2f} (diff={diff:.2f})"
        )


def test_threaded_solve_scenarios_and_parallel_free_hit_preserve_results() -> None:
    ctx = _make_large_pool_ctx(num_players=75, horizon=4, sub_probability=0.0)
    fh_benefits = calculate_free_hit_benefits_for_horizon(
        start_gw=16,
        planning_horizon=4,
        budget=1000,
        predictions_df=ctx["predictions"],
        gw_data_df=ctx["gw_data"],
        watchlist_players=ctx["watchlist"],
    )
    assert len(fh_benefits) == 4
    assert all(fh_benefits[gw]["status"] == "Optimal" for gw in range(16, 20))

    scenarios = [
        {"name": "FH GW17", "free_hit_gws": [17], "bench_boost_gw": -1, "triple_captain_gw": -1, "force_wildcard_gw": None},
        {"name": "FH GW18", "free_hit_gws": [18], "bench_boost_gw": -1, "triple_captain_gw": -1, "force_wildcard_gw": None},
    ]
    progress_events: list[tuple[int, int]] = []
    results = solve_scenarios(
        scenarios,
        ctx,
        workers=4,
        progress=False,
        on_progress=lambda d, t: progress_events.append((d, t)),
    )
    assert len(results) == 2
    assert [r["scenario"]["name"] for r in results] == ["FH GW17", "FH GW18"]
    assert all(r["status"] == "solved" and r["proven_optimal"] for r in results)
    assert len(progress_events) == 2


def test_infeasible_large_pool_model_returns_false() -> None:
    ctx = _make_large_pool_ctx(num_players=75, horizon=4)
    # Contradiction: force 4 forwards to start in GW16 when FPL allows max 3
    ctx["forced_lineup"] = [(65, [16]), (66, [16]), (67, [16]), (68, [16])]
    scenario = {"name": "No FH", "free_hit_gws": [], "bench_boost_gw": -1, "triple_captain_gw": -1, "force_wildcard_gw": None}
    solver = build_solver(scenario, ctx)
    solver.build_model()
    assert solver.solve(time_limit=10, mip_gap=0.01) is False
    assert solver.prob.status == pulp.LpStatusInfeasible


def test_large_pool_respects_no_wildcard_and_no_bench_boost_gws() -> None:
    ctx = _make_large_pool_ctx(num_players=75, horizon=4)
    ctx["no_wildcard_gws"] = [16, 17, 18]
    ctx["no_bench_boost_gws"] = [16, 17, 19]
    scenario = {"name": "No FH", "free_hit_gws": [], "bench_boost_gw": -1, "triple_captain_gw": -1, "force_wildcard_gw": None}
    solver = build_solver(scenario, ctx)
    solver.build_model()
    assert solver.solve(time_limit=20, mip_gap=0.01)
    sol = solver.extract_solution()
    # GW16..18 blocked for WC across GW19 cutoff -> WC can only land in GW19 (t=4)
    assert "wildcard" in sol["chips"][4]
    for t in (1, 2, 3):
        assert "wildcard" not in sol["chips"][t]
    # GW16, 17, 19 blocked for BB -> BB can only land in GW18 (t=3)
    assert "bench_boost" in sol["chips"][3]
    for t in (1, 2, 4):
        assert "bench_boost" not in sol["chips"][t]


def test_fetch_supabase_rows_parallel_reassembles_pages_in_order() -> None:
    all_items = [{"id": i} for i in range(25)]

    def fake_get(url, headers=None, params=None, timeout=15, verify=True):
        rng = headers["Range"]
        start_s, end_s = rng.split("-")
        start, end = int(start_s), int(end_s)
        chunk = all_items[start : end + 1]
        resp_headers = {"Content-Range": f"{start}-{start + len(chunk) - 1}/{len(all_items)}"}
        return SimpleNamespace(
            status_code=200,
            headers=resp_headers,
            raise_for_status=lambda: None,
            json=lambda: chunk,
        )

    with patch("fpl.api.requests.get", side_effect=fake_get):
        rows = fpl_api.fetch_supabase_rows_parallel(
            "https://example.supabase.co", "secret-key", "player_gw_history", "*", page_size=10
        )

    assert rows == all_items


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
    print("ALL FAST SOLVER TESTS PASSED")
