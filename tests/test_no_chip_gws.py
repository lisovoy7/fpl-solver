"""Per-gameweek chip blocking (`no_wildcard_gws`, `no_free_hit_gws`,
`no_bench_boost_gws`, `no_triple_captain_gws`).

Verifies that:
1. Blocking Wildcard in its natural winning GW pushes it to an unblocked GW,
   and blocking every GW (including the GW19 half-season deadline) stays feasible
   without using Wildcard.
2. Blocking Wildcard on GW16-18 while leaving GW19 open still plays the expiring
   first-half Wildcard in GW19.
3. Blocking Bench Boost in its natural winning GW (MILP decision variable) pushes
   it to an unblocked GW, and blocking all GWs stays feasible with no Bench Boost.
4. Blocking Free Hit removes those GWs from `generate_chip_scenarios`, handles
   blocking all or all-but-one weeks before GW19 expiry cleanly, and skips them
   in `calculate_free_hit_benefits_for_horizon`.
5. Blocking Triple Captain removes those GWs from `generate_chip_scenarios` and
   `triple_captain_candidate_gws` / `find_best_triple_captain_gw`.
6. `OptimizeRequest` rejects forcing and blocking the same chip in the same GW.
7. Out-of-range blocked GWs are safely ignored inside the solver.

Runnable directly (``python tests/test_no_chip_gws.py``) or under pytest.
"""

import os
import sys

import pandas as pd
from pydantic import ValidationError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api_server import OptimizeRequest  # noqa: E402
from fpl.free_hit import (  # noqa: E402
    bench_boost_candidate_gws,
    calculate_free_hit_benefits_for_horizon,
    find_best_triple_captain_gw,
    generate_chip_scenarios,
    triple_captain_candidate_gws,
)
from fpl.scenario_runner import build_solver  # noqa: E402
from fpl.solver import FPLSolver  # noqa: E402

GKS = [101, 102]
DEFS = [103, 104, 105, 106, 107]
MIDS = [108, 109, 110, 111, 112]
FWDS = [113, 114, 115]
SQUAD = GKS + DEFS + MIDS + FWDS

# 6 strong replacements (4 DEF + 2 MID) so Wildcard in the earliest unblocked GW
# is strictly optimal (cannot fix all weak starters via 1 FT/week before GW12).
REPLACEMENTS_DEF = [201, 202, 203, 204]
REPLACEMENTS_MID = [205, 206]
REPLACEMENTS = REPLACEMENTS_DEF + REPLACEMENTS_MID
WEAK = DEFS[:4] + MIDS[:2]

POSITIONS = (
    {p: 'GK' for p in GKS}
    | {p: 'DEF' for p in DEFS + REPLACEMENTS_DEF}
    | {p: 'MID' for p in MIDS + REPLACEMENTS_MID}
    | {p: 'FWD' for p in FWDS}
)
POOL = SQUAD + REPLACEMENTS


def _build_and_solve(
    start_gw: int,
    horizon: int,
    *,
    wildcard_available: bool = False,
    bench_boost_available: bool = False,
    no_wildcard_gws=None,
    no_bench_boost_gws=None,
    free_hit_gws=None,
    bench_peak_gw: int | None = None,
    bench_second_gw: int | None = None,
):
    rows = []
    for gw in range(start_gw, start_gw + horizon):
        gw_boost = 4.0 if bench_peak_gw == gw else (2.5 if bench_second_gw == gw else 0.0)
        for p in POOL:
            if p in WEAK:
                pts = 3.0 + gw_boost
            elif p in REPLACEMENTS:
                pts = 9.0 + gw_boost
            else:
                pts = 5.0 + gw_boost
            rows.append({'element': p, 'event': gw, 'predicted_points': pts})

    solver = FPLSolver(
        planning_horizon=horizon,
        budget=1000,
        start_gw=start_gw,
        solver_name='HIGHS',
        free_hit_gws=free_hit_gws,
        no_wildcard_gws=no_wildcard_gws,
        no_bench_boost_gws=no_bench_boost_gws,
    )
    solver.load_predictions(pd.DataFrame(rows))
    solver.players = pd.DataFrame({
        'element': POOL,
        'name': [str(p) for p in POOL],
        'position': [POSITIONS[p] for p in POOL],
        'value': [50] * len(POOL),
        'team': [(i % 10) + 1 for i in range(len(POOL))],
    })
    solver.set_initial_squad(list(SQUAD), available_transfers=1)
    solver.set_chip_state(
        wildcard_first_half=0 if wildcard_available else 1,
        wildcard_second_half=1,
        bench_boost_first_half=0 if bench_boost_available else 1,
        bench_boost_second_half=1,
    )
    solver.build_model()
    assert solver.solve(time_limit=15), f"Expected feasible solve (status={solver.prob.status})"
    return solver.extract_solution()


def _chip_gws(solution: dict, start_gw: int, chip: str) -> list[int]:
    return [
        start_gw + t - 1
        for t, chips in sorted(solution['chips'].items())
        if chip in chips
    ]


def test_no_wildcard_gws_shifts_wildcard():
    # Unconstrained: Wildcard wants GW10 (first week) to bring in all 4 strong DEFs immediately.
    sol_free = _build_and_solve(10, 4, wildcard_available=True)
    assert _chip_gws(sol_free, 10, 'wildcard') == [10]

    # Block GW10 and GW11 -> Wildcard moves to GW12 (not 10 or 11).
    sol_blocked = _build_and_solve(
        10, 4, wildcard_available=True, no_wildcard_gws=[10, 11],
    )
    wc_gws = _chip_gws(sol_blocked, 10, 'wildcard')
    assert 10 not in wc_gws and 11 not in wc_gws
    assert wc_gws == [12], f"Expected Wildcard shifted to GW12, got {wc_gws}"


def test_no_wildcard_gws_across_gw19_expiry_stays_feasible():
    # Horizon GW16..19 includes the first-half deadline GW19.
    # Blocking GW16-18 leaves GW19 open -> expiring WC plays in GW19.
    sol_leave_19 = _build_and_solve(
        16, 4, wildcard_available=True, no_wildcard_gws=[16, 17, 18],
    )
    assert _chip_gws(sol_leave_19, 16, 'wildcard') == [19]

    # Blocking ALL remaining weeks GW16-19 -> stays feasible and plays no Wildcard.
    sol_block_all = _build_and_solve(
        16, 4, wildcard_available=True, no_wildcard_gws=[16, 17, 18, 19],
    )
    assert _chip_gws(sol_block_all, 16, 'wildcard') == []

    # Blocking GW16-18 while FH occupies GW19 -> no unblocked week left -> feasible, no WC.
    sol_fh_19 = _build_and_solve(
        16, 4, wildcard_available=True, no_wildcard_gws=[16, 17, 18], free_hit_gws=[19],
    )
    assert _chip_gws(sol_fh_19, 16, 'wildcard') == []


def test_no_bench_boost_gws_shifts_and_blocks_all():
    # Bench peaks in GW10, second-best in GW12.
    sol_free = _build_and_solve(
        10, 4, bench_boost_available=True, bench_peak_gw=10, bench_second_gw=12,
    )
    assert _chip_gws(sol_free, 10, 'bench_boost') == [10]

    # Block GW10 and GW11 -> BB shifts to GW12.
    sol_shifted = _build_and_solve(
        10, 4, bench_boost_available=True,
        bench_peak_gw=10, bench_second_gw=12,
        no_bench_boost_gws=[10, 11],
    )
    bb_gws = _chip_gws(sol_shifted, 10, 'bench_boost')
    assert 10 not in bb_gws and 11 not in bb_gws
    assert bb_gws == [12], f"Expected Bench Boost shifted to GW12, got {bb_gws}"

    # Block all weeks -> feasible with no Bench Boost.
    sol_all = _build_and_solve(
        10, 4, bench_boost_available=True,
        bench_peak_gw=10, bench_second_gw=12,
        no_bench_boost_gws=[10, 11, 12, 13],
    )
    assert _chip_gws(sol_all, 10, 'bench_boost') == []


def test_out_of_range_blocked_gws_ignored():
    sol = _build_and_solve(
        10, 3, wildcard_available=True, bench_boost_available=True,
        bench_peak_gw=11, no_wildcard_gws=[1, 38], no_bench_boost_gws=[2, 35],
    )
    assert _chip_gws(sol, 10, 'wildcard') == [10]
    assert _chip_gws(sol, 10, 'bench_boost') == [11]


def test_generate_chip_scenarios_blocks_fh_bb_tc():
    # GW16-19 (includes GW19 deadline)
    scens = generate_chip_scenarios(
        start_gw=16, planning_horizon=4,
        free_hits_used_first_half=0, free_hits_used_second_half=1,
        bench_boost_used_first_half=0, bench_boost_used_second_half=1,
        triple_captain_used_first_half=0, triple_captain_used_second_half=1,
        no_free_hit_gws=[16, 17],
        no_bench_boost_gws=[16, 18],
        no_triple_captain_gws=[17, 19],
    )
    for s in scens:
        assert 16 not in s["free_hit_gws"] and 17 not in s["free_hit_gws"]
        assert s["bench_boost_gw"] not in (16, 18)
        assert s["triple_captain_gw"] not in (17, 19)
    # FH still has 2 unblocked weeks (18, 19) so must_use_first holds:
    fh_sets = {tuple(s["free_hit_gws"]) for s in scens}
    assert fh_sets == {(18,), (19,)}

    # Blocking GW16-18 leaves only GW19 for FH -> [] option is included too.
    scens_one_left = generate_chip_scenarios(
        start_gw=16, planning_horizon=4,
        free_hits_used_first_half=0, free_hits_used_second_half=1,
        bench_boost_used_first_half=1, bench_boost_used_second_half=1,
        triple_captain_used_first_half=1, triple_captain_used_second_half=1,
        no_free_hit_gws=[16, 17, 18],
    )
    assert {tuple(s["free_hit_gws"]) for s in scens_one_left} == {(), (19,)}

    # Blocking ALL weeks GW16-19 for FH -> only "No Free Hit" scenario remains.
    scens_none_left = generate_chip_scenarios(
        start_gw=16, planning_horizon=4,
        free_hits_used_first_half=0, free_hits_used_second_half=1,
        bench_boost_used_first_half=1, bench_boost_used_second_half=1,
        triple_captain_used_first_half=1, triple_captain_used_second_half=1,
        no_free_hit_gws=[16, 17, 18, 19],
    )
    assert {tuple(s["free_hit_gws"]) for s in scens_none_left} == {()}


def test_triple_captain_and_bb_candidate_gws_filtering():
    tc_gws = triple_captain_candidate_gws(
        start_gw=16, planning_horizon=4,
        used_first_half=0, used_second_half=1,
        blocked_gws=[16, 18],
    )
    assert tc_gws == [17, 19]

    bb_gws = bench_boost_candidate_gws(
        start_gw=16, planning_horizon=4,
        used_first_half=0, used_second_half=1,
        blocked_gws=[17, 19],
    )
    assert bb_gws == [16, 18]

    # find_best_triple_captain_gw skips blocked GW16 (12 pts) and picks GW17 (9 pts)
    captains = {1: 108, 2: 108, 3: 108, 4: 108}
    xp = {(108, 16): 12.0, (108, 17): 9.0, (108, 18): 11.0, (108, 19): 7.0}
    best_gw, bonus = find_best_triple_captain_gw(
        captains_by_t=captains, expected_points=xp, wildcard_gws=[],
        start_gw=16, horizon=4, free_hit_gws=[], bench_boost_gw=-1,
        candidate_gws=tc_gws, sub_probability=0.0,
    )
    assert best_gw == 17 and bonus == 9.0

    # All GWs blocked -> returns (None, 0.0)
    empty_tc = triple_captain_candidate_gws(
        start_gw=16, planning_horizon=4,
        used_first_half=0, used_second_half=1,
        blocked_gws=[16, 17, 18, 19],
    )
    assert empty_tc == []
    best_gw_none, bonus_none = find_best_triple_captain_gw(
        captains_by_t=captains, expected_points=xp, wildcard_gws=[],
        start_gw=16, horizon=4, free_hit_gws=[], bench_boost_gw=-1,
        candidate_gws=empty_tc, sub_probability=0.0,
    )
    assert best_gw_none is None and bonus_none == 0.0


def test_optimize_request_rejects_force_and_block_conflict():
    for force_key, block_key in (
        ("force_wildcard_gw", "no_wildcard_gws"),
        ("force_free_hit_gw", "no_free_hit_gws"),
        ("force_bench_boost_gw", "no_bench_boost_gws"),
        ("force_triple_captain_gw", "no_triple_captain_gws"),
    ):
        try:
            OptimizeRequest(
                team_id=12345,
                free_transfers=1,
                **{force_key: 16, block_key: [16, 17]},
            )
            raise AssertionError(f"Expected ValidationError for {force_key} vs {block_key}")
        except ValidationError:
            pass

        # Non-overlapping force + block is valid.
        req = OptimizeRequest(
            team_id=12345,
            free_transfers=1,
            **{force_key: 18, block_key: [16, 17]},
        )
        assert getattr(req, force_key) == 18
        assert getattr(req, block_key) == [16, 17]


def test_fh_benefits_skips_blocked_gws():
    rows = []
    for gw in (16, 17, 18):
        for i, p in enumerate(POOL):
            rows.append({
                'element': p,
                'event': gw,
                'predicted_points': 5.0,
                'name': str(p),
                'position': POSITIONS[p],
                'player_team_id': (i % 10) + 1,
            })
    preds = pd.DataFrame(rows)
    gw_data = pd.DataFrame({
        'element': POOL,
        'name': [str(p) for p in POOL],
        'position': [POSITIONS[p] for p in POOL],
        'value': [50] * len(POOL),
        'player_team_id': [(i % 10) + 1 for i in range(len(POOL))],
        'GW': [15] * len(POOL),
        'minutes': [90] * len(POOL),
        'total_points': [5] * len(POOL),
    })
    benefits = calculate_free_hit_benefits_for_horizon(
        start_gw=16, planning_horizon=3, budget=1000,
        predictions_df=preds, gw_data_df=gw_data, watchlist_players=POOL,
        blocked_gws=[16, 18],
    )
    assert set(benefits.keys()) == {17}
    assert benefits[17]["status"] == "Optimal"
    assert benefits[17]["total_points"] > 0


def test_build_solver_forwards_no_chip_gws():
    rows = [
        {
            'element': p,
            'event': gw,
            'predicted_points': 5.0,
            'name': str(p),
            'position': POSITIONS[p],
            'player_team_id': (i % 10) + 1,
        }
        for gw in (16, 17)
        for i, p in enumerate(POOL)
    ]
    preds = pd.DataFrame(rows)
    gw_data = pd.DataFrame({
        'element': POOL,
        'name': [str(p) for p in POOL],
        'position': [POSITIONS[p] for p in POOL],
        'value': [50] * len(POOL),
        'player_team_id': [(i % 10) + 1 for i in range(len(POOL))],
        'GW': [15] * len(POOL),
        'minutes': [90] * len(POOL),
        'total_points': [5] * len(POOL),
    })
    ctx = {
        "horizon": 2,
        "budget": 1000,
        "start_gw": 16,
        "points_multiplier": None,
        "forced_lineup": None,
        "non_playing": None,
        "first_gw_penalty": -1,
        "sub_probability": 0.0,
        "predictions": preds,
        "gw_data": gw_data,
        "watchlist": POOL,
        "current_squad": list(SQUAD),
        "free_transfers": 1,
        "wildcard_first_half": 0,
        "wildcard_second_half": 1,
        "bench_boost_first_half": 0,
        "bench_boost_second_half": 1,
        "no_wildcard_gws": [16],
        "no_bench_boost_gws": [17],
    }
    scenario = {
        "name": "No chips",
        "free_hit_gws": [],
        "bench_boost_gw": -1,
        "triple_captain_gw": -1,
        "force_wildcard_gw": None,
    }
    solver = build_solver(scenario, ctx)
    assert solver is not None
    assert solver.no_wildcard_gws == [16]
    assert solver.no_bench_boost_gws == [17]


if __name__ == "__main__":
    for fn in (
        test_no_wildcard_gws_shifts_wildcard,
        test_no_wildcard_gws_across_gw19_expiry_stays_feasible,
        test_no_bench_boost_gws_shifts_and_blocks_all,
        test_out_of_range_blocked_gws_ignored,
        test_generate_chip_scenarios_blocks_fh_bb_tc,
        test_triple_captain_and_bb_candidate_gws_filtering,
        test_optimize_request_rejects_force_and_block_conflict,
        test_fh_benefits_skips_blocked_gws,
        test_build_solver_forwards_no_chip_gws,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
