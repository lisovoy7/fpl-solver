"""Unit and integration tests for the bench-vs-lineup template tie-breaker."""

import pandas as pd
import pytest

from api_server import SOLVER_POLICY_DEFAULTS, _format_solution
from fpl.lineup_tiebreaker import (
    DEFAULT_LINEUP_TEMPLATE_BONUS,
    apply_template_tiebreaker_to_free_hit,
    apply_template_tiebreaker_to_solution,
    build_template_bonus_map,
    choose_template_lineup,
    compute_template_bonus,
)
from fpl.solver import FPLSolver


def _make_15_squad():
    """Build a standard 2 GK / 5 DEF / 5 MID / 3 FWD squad with positions."""
    positions = {
        1: "GK", 2: "GK",
        11: "DEF", 12: "DEF", 13: "DEF", 14: "DEF", 15: "DEF",
        21: "MID", 22: "MID", 23: "MID", 24: "MID", 25: "MID",
        31: "FWD", 32: "FWD", 33: "FWD",
    }
    squad = list(positions.keys())
    return squad, positions


def _make_bootstrap_from_specs(specs):
    """specs: dict[pid -> (tsb_str, now_cost_tenths, position_code)]"""
    pos_to_type = {"GK": 1, "DEF": 2, "MID": 3, "FWD": 4}
    elements = []
    for pid, (tsb, cost, pos) in specs.items():
        elements.append(
            {
                "id": pid,
                "first_name": "Player",
                "second_name": str(pid),
                "web_name": f"P{pid}",
                "element_type": pos_to_type[pos],
                "now_cost": cost,
                "selected_by_percent": str(tsb),
                "team": (pid % 10) + 1,
            }
        )
    return {
        "elements": elements,
        "teams": [{"id": i, "short_name": f"T{i}", "name": f"Team{i}"} for i in range(1, 21)],
    }


def test_template_bonus_formula_bounds_and_blend():
    assert compute_template_bonus(0.0, 4.0) == pytest.approx(0.0)
    assert compute_template_bonus(50.0, 12.0) == pytest.approx(0.30)
    assert compute_template_bonus(75.0, 15.0) == pytest.approx(0.30)
    assert compute_template_bonus(60.0, 14.0, max_bonus=0.0) == 0.0

    # Template star (45% TSB, £10.0m) vs cheap differential (3% TSB, £4.5m)
    star = compute_template_bonus(45.0, 10.0)
    diff = compute_template_bonus(3.0, 4.5)
    assert 0.20 < (star - diff) < 0.30

    # Returning expensive star with dipped ownership still gets a small price edge
    returning_star = compute_template_bonus(5.0, 11.0)
    assert returning_star > diff

    # Bootstrap parsing handles string TSB, ints, and malformed values
    boot = {
        "elements": [
            {"id": 10, "selected_by_percent": "45.0", "now_cost": 100},
            {"id": 11, "selected_by_percent": "bad", "now_cost": None},
            {"id": None, "selected_by_percent": "50.0", "now_cost": 120},
        ]
    }
    bmap = build_template_bonus_map(boot, max_bonus=0.30)
    assert bmap[10] == pytest.approx(star)
    assert bmap[11] == pytest.approx(0.0)
    assert None not in bmap


def test_close_call_flips_to_template_player_across_positions():
    squad, positions = _make_15_squad()
    # Original pure-xP XI: 4-4-2 starting DEF 14 (4.5 xP, 3% TSB, £4.5m)
    # and benching MID 25 (4.3 xP, 45% TSB, £10.0m).
    orig_starters = [1, 11, 12, 13, 14, 21, 22, 23, 24, 31, 32]
    xp = {
        1: 4.2, 2: 2.5,
        11: 5.0, 12: 4.8, 13: 4.7, 14: 4.5, 15: 3.1,
        21: 6.5, 22: 5.5, 23: 5.2, 24: 4.9, 25: 4.3,
        31: 7.0, 32: 5.1, 33: 3.2,
    }
    bonuses = {p: compute_template_bonus(10.0, 6.0) for p in squad}
    bonuses[14] = compute_template_bonus(3.0, 4.5)    # ~0.018
    bonuses[25] = compute_template_bonus(45.0, 10.0)  # ~0.259 (delta ~0.24 > 0.20)

    starters, bench, vc, changed = choose_template_lineup(
        squad=squad,
        current_starters=orig_starters,
        positions=positions,
        xp_by_player=xp,
        template_bonus=bonuses,
        captain=31,
        vice_captain=21,
    )
    assert changed is True
    assert 25 in starters
    assert 14 in bench
    assert len(starters) == 11
    assert len(bench) == 4
    assert vc == 21


def test_real_xp_gap_is_not_overruled():
    squad, positions = _make_15_squad()
    orig_starters = [1, 11, 12, 13, 14, 21, 22, 23, 24, 31, 32]
    xp = {
        1: 4.2, 2: 2.5,
        11: 5.0, 12: 4.8, 13: 4.7, 14: 4.5, 15: 3.1,
        21: 6.5, 22: 5.5, 23: 5.2, 24: 4.9, 25: 3.9,  # 0.6 xP behind DEF 14
        31: 7.0, 32: 5.1, 33: 3.2,
    }
    bonuses = {p: compute_template_bonus(10.0, 6.0) for p in squad}
    bonuses[14] = compute_template_bonus(1.0, 4.0)    # ~0.005
    bonuses[25] = compute_template_bonus(70.0, 14.0)  # 0.300 (max)

    starters, bench, _vc, changed = choose_template_lineup(
        squad=squad,
        current_starters=orig_starters,
        positions=positions,
        xp_by_player=xp,
        template_bonus=bonuses,
        captain=31,
        vice_captain=21,
    )
    assert changed is False
    assert 14 in starters
    assert 25 in bench


def test_respects_min_formation_and_forced_formation():
    squad, positions = _make_15_squad()
    # 3-4-3: only 3 DEFs starting — DEF 13 (4.5 xP) cannot be benched for MID 25 (4.35 xP)
    orig_343 = [1, 11, 12, 13, 21, 22, 23, 24, 31, 32, 33]
    xp = {
        1: 4.2, 2: 2.5,
        11: 5.5, 12: 5.2, 13: 4.5, 14: 3.0, 15: 2.8,
        21: 6.5, 22: 6.0, 23: 5.8, 24: 5.5, 25: 4.35,
        31: 7.0, 32: 6.2, 33: 5.4,
    }
    bonuses = {p: compute_template_bonus(10.0, 6.0) for p in squad}
    bonuses[13] = compute_template_bonus(2.0, 4.5)
    bonuses[25] = compute_template_bonus(60.0, 13.0)

    starters, bench, _vc, changed = choose_template_lineup(
        squad=squad,
        current_starters=orig_343,
        positions=positions,
        xp_by_player=xp,
        template_bonus=bonuses,
        captain=31,
        vice_captain=21,
    )
    assert changed is False
    assert sum(1 for p in starters if positions[p] == "DEF") == 3

    # Forced 4-4-2 formation blocks switching to 3-5-2 even when 4 DEFs are starting
    orig_442 = [1, 11, 12, 13, 14, 21, 22, 23, 24, 31, 32]
    xp_442 = {**xp, 14: 4.5, 33: 3.0}
    bonuses_442 = {**bonuses, 14: compute_template_bonus(2.0, 4.5)}
    starters2, _bench2, _vc2, changed2 = choose_template_lineup(
        squad=squad,
        current_starters=orig_442,
        positions=positions,
        xp_by_player=xp_442,
        template_bonus=bonuses_442,
        captain=31,
        vice_captain=21,
        forced_formation={"DEF": 4, "MID": 4, "FWD": 2},
    )
    assert changed2 is False
    assert 14 in starters2


def test_respects_forced_starters_forced_bench_captain_and_updates_vc():
    squad, positions = _make_15_squad()
    orig_starters = [1, 11, 12, 13, 14, 21, 22, 23, 24, 31, 32]
    xp = {
        1: 4.2, 2: 2.5,
        11: 5.0, 12: 4.8, 13: 4.7, 14: 4.5, 15: 3.1,
        21: 6.5, 22: 5.5, 23: 5.2, 24: 4.9, 25: 4.35,
        31: 7.0, 32: 5.1, 33: 3.2,
    }
    bonuses = {p: compute_template_bonus(10.0, 6.0) for p in squad}
    bonuses[14] = compute_template_bonus(2.0, 4.5)
    bonuses[25] = compute_template_bonus(55.0, 12.0)

    # Forced starter 14 cannot be benched
    s1, _b1, _vc1, ch1 = choose_template_lineup(
        squad, orig_starters, positions, xp, bonuses,
        captain=31, vice_captain=21, forced_starters={14},
    )
    assert ch1 is False
    assert 14 in s1

    # Forced bench 25 cannot be promoted
    s2, b2, _vc2, ch2 = choose_template_lineup(
        squad, orig_starters, positions, xp, bonuses,
        captain=31, vice_captain=21, forced_bench={25},
    )
    assert ch2 is False
    assert 25 in b2

    # Captain 14 cannot be benched
    s3, _b3, _vc3, ch3 = choose_template_lineup(
        squad, orig_starters, positions, xp, bonuses,
        captain=14, vice_captain=21,
    )
    assert ch3 is False
    assert 14 in s3

    # Forced vice-captain 14 cannot be benched
    s4, _b4, vc4, ch4 = choose_template_lineup(
        squad, orig_starters, positions, xp, bonuses,
        captain=31, vice_captain=14, forced_vice_captain=14,
    )
    assert ch4 is False
    assert 14 in s4 and vc4 == 14

    # Unforced vice-captain 14 gets benched -> VC cleanly re-selected from new starters
    s5, b5, vc5, ch5 = choose_template_lineup(
        squad, orig_starters, positions, xp, bonuses,
        captain=31, vice_captain=14,
    )
    assert ch5 is True
    assert 14 in b5
    assert vc5 in s5 and vc5 != 31 and vc5 == 21


def test_never_promotes_non_playing_blank_fodder_or_low_xp_player():
    squad, positions = _make_15_squad()
    orig_starters = [1, 11, 12, 13, 14, 21, 22, 23, 24, 31, 32]
    # Starter 14 has 2.1 xP; template star 25 on bench has 1.95 xP (<= hit_xp_threshold 2.0)
    xp = {
        1: 4.2, 2: 2.5,
        11: 5.0, 12: 4.8, 13: 4.7, 14: 2.1, 15: 0.0,
        21: 6.5, 22: 5.5, 23: 5.2, 24: 4.9, 25: 1.95,
        31: 7.0, 32: 5.1, 33: 0.0,
    }
    bonuses = {p: compute_template_bonus(5.0, 5.0) for p in squad}
    bonuses[14] = compute_template_bonus(1.0, 4.0)
    bonuses[25] = compute_template_bonus(70.0, 14.0)
    bonuses[33] = compute_template_bonus(70.0, 14.0)

    # Blocked by hit_xp_threshold (1.95 <= 2.0)
    s1, b1, _vc1, ch1 = choose_template_lineup(
        squad, orig_starters, positions, xp, bonuses,
        captain=31, vice_captain=21, hit_xp_threshold=2.0,
    )
    assert ch1 is False
    assert 25 in b1 and 33 in b1

    # Blocked by non_playing even if xP were somehow above threshold
    xp_high = {**xp, 14: 4.5, 25: 4.4}
    s2, b2, _vc2, ch2 = choose_template_lineup(
        squad, orig_starters, positions, xp_high, bonuses,
        captain=31, vice_captain=21, non_playing={25},
    )
    assert ch2 is False
    assert 25 in b2

    # Blocked by fodder_only
    s3, b3, _vc3, ch3 = choose_template_lineup(
        squad, orig_starters, positions, xp_high, bonuses,
        captain=31, vice_captain=21, fodder_only={25},
    )
    assert ch3 is False
    assert 25 in b3


def test_free_hit_tiebreaker_updates_details_and_reconciles_total():
    squad, positions = _make_15_squad()
    orig_starters = {1, 11, 12, 13, 14, 21, 22, 23, 24, 31, 32}
    xp = {
        1: 4.2, 2: 2.5,
        11: 5.0, 12: 4.8, 13: 4.7, 14: 4.5, 15: 3.1,
        21: 6.5, 22: 5.5, 23: 5.2, 24: 4.9, 25: 4.3,
        31: 7.0, 32: 5.1, 33: 3.2,
    }
    squad_details = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for p in squad:
        squad_details[positions[p]].append(
            {
                "element": p,
                "name": f"P{p}",
                "cost": 50,
                "points": xp[p],
                "is_starter": p in orig_starters,
                "is_captain": p == 31,
                "is_vice_captain": p == 21,
            }
        )
    orig_total = sum(xp[p] for p in orig_starters) + xp[31]
    fh_in = {
        "status": "Optimal",
        "squad": squad,
        "lineup": sorted(orig_starters),
        "captain": 31,
        "vice_captain": 21,
        "total_points": orig_total,
        "squad_details": squad_details,
    }
    bonuses = {p: compute_template_bonus(10.0, 6.0) for p in squad}
    bonuses[14] = compute_template_bonus(2.0, 4.5)
    bonuses[25] = compute_template_bonus(50.0, 11.0)

    fh_out, delta = apply_template_tiebreaker_to_free_hit(
        fh_in, gw=20, start_gw=20, template_bonus=bonuses
    )
    assert delta == pytest.approx(-0.2)
    assert fh_out["total_points"] == pytest.approx(orig_total - 0.2)
    assert 25 in fh_out["lineup"]
    assert 14 not in fh_out["lineup"]
    # Input dict must not be mutated
    assert 14 in fh_in["lineup"]
    assert fh_in["total_points"] == pytest.approx(orig_total)


def test_end_to_end_solution_and_format_solution_reconcile_points():
    assert SOLVER_POLICY_DEFAULTS["lineup_template_bonus"] == pytest.approx(
        DEFAULT_LINEUP_TEMPLATE_BONUS
    )

    squad, positions = _make_15_squad()
    # Two-GW horizon: GW10 (normal, 0.2 xP close call) and GW11 (Bench Boost, 0.2 xP close call)
    pred_rows = []
    gw_rows = []
    specs = {}
    xp_gw10 = {
        1: 4.2, 2: 2.5,
        11: 5.0, 12: 4.8, 13: 4.7, 14: 4.5, 15: 3.1,
        21: 6.5, 22: 5.5, 23: 5.2, 24: 4.9, 25: 4.3,
        31: 7.0, 32: 5.1, 33: 3.2,
    }
    for p in squad:
        pos = positions[p]
        cost = 100 if p == 25 else (45 if p == 14 else 60)
        tsb = "48.0" if p == 25 else ("2.5" if p == 14 else "12.0")
        specs[p] = (tsb, cost, pos)
        gw_rows.append(
            {
                "element": p,
                "GW": 9,
                "name": f"P{p}",
                "position": pos,
                "value": float(cost),
                "player_team_id": (p % 10) + 1,
            }
        )
        for gw in (10, 11):
            pred_rows.append(
                {
                    "element": p,
                    "event": gw,
                    "predicted_points": xp_gw10[p],
                    "name": f"P{p}",
                    "position": pos,
                    "player_team_id": (p % 10) + 1,
                }
            )

    bootstrap = _make_bootstrap_from_specs(specs)
    preds_df = pd.DataFrame(pred_rows)
    gw_df = pd.DataFrame(gw_rows)

    solver = FPLSolver(
        planning_horizon=2,
        budget=1000.0,
        start_gw=10,
        solver_name="HIGHS",
        bench_boost_gw=11,
        sub_probability=0.0,
        no_transfer_gws=[10, 11],
    )
    solver.load_predictions(preds_df)
    solver.load_player_data(gw_df, preds_df, player_subset=squad)
    solver.set_initial_squad(squad, available_transfers=1)
    solver.set_chip_state(
        wildcard_first_half=1, wildcard_second_half=1,
        bench_boost_first_half=0, bench_boost_second_half=1,
    )
    solver.build_model()
    assert solver.solve(time_limit=15, mip_gap=0.0)
    solution = solver.extract_solution()

    # Pure xP starts DEF 14 (4.5) and benches MID 25 (4.3) in GW10
    assert 14 in solution["lineups"][1]["starters"]
    assert 25 in solution["lineups"][1]["bench"]
    orig_obj = solution["objective_value"]

    bonuses = build_template_bonus_map(bootstrap, max_bonus=0.30)
    delta = apply_template_tiebreaker_to_solution(solution, solver, bonuses, max_bonus=0.30)

    # GW10 swapped (-0.2 xP); GW11 is Bench Boost so swapped displayed XI with 0.0 delta
    assert 25 in solution["lineups"][1]["starters"]
    assert 14 in solution["lineups"][1]["bench"]
    assert 25 in solution["lineups"][2]["starters"]
    assert 14 in solution["lineups"][2]["bench"]
    assert delta == pytest.approx(-0.2)
    assert solution["objective_value"] == pytest.approx(orig_obj - 0.2)

    formatted = _format_solution(
        solution, solver, solver.players, 10, solution["objective_value"],
        "No chips | BB GW11", {}, bootstrap,
    )
    gw_sum = sum(g["expected_points"] for g in formatted["gameweeks"])
    assert formatted["objective"] == pytest.approx(gw_sum, abs=0.15)
    # Displayed xP for MID 25 is still true 4.3, never boosted
    gw10_starters = {s["id"]: s for s in formatted["gameweeks"][0]["starters"]}
    assert gw10_starters[25]["expected_points"] == pytest.approx(4.3)
