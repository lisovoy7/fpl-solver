"""Tests for Free Hit bench-fodder fallback, 0-minute forced players, and infeasible Free Hit rejection."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import api_server as A  # noqa: E402
from fpl.free_hit import (  # noqa: E402
    FreeHitPlans,
    build_free_hit_bench_fodder_df,
    calculate_optimal_free_hit_squad,
    needs_main_pool_bench_fodder,
)
from fpl.solver import FPLSolver  # noqa: E402


def _make_gw17_frames():
    """Build predictions_df, gw_data_df, watchlist, and bootstrap mimicking Shir Cohavi's GW17 case."""
    pred_rows = []
    gw_rows = []

    def add_player(pid, name, pos, club, cost_tenths, xp, in_predictions=True):
        gw_rows.append(
            {
                "element": pid,
                "name": name,
                "position": pos,
                "player_team_id": club,
                "value": cost_tenths,
                "round": 15,
            }
        )
        if in_predictions:
            pred_rows.append(
                {
                    "element": pid,
                    "name": name,
                    "position": pos,
                    "player_team_id": club,
                    "value": cost_tenths,
                    "event": 17,
                    "predicted_points": xp,
                }
            )

    # 11 locked starters totaling £86.2m (862 tenths), with 3 Everton players (club 7)
    starters = [
        (226, "Pickford", "GK", 7, 55, 2.9),
        (8, "Calafiori", "DEF", 1, 56, 4.7),
        (115, "De Cuyper", "DEF", 5, 57, 4.1),
        (229, "Tarkowski", "DEF", 7, 61, 3.4),
        (40, "Rogers", "MID", 2, 80, 5.1),
        (124, "Gross", "MID", 5, 63, 5.3),
        (366, "Wirtz", "MID", 12, 81, 5.1),
        (426, "Bruno", "MID", 14, 117, 5.1),
        (106, "Thiago", "FWD", 4, 77, 4.5),
        (249, "Barry", "FWD", 7, 57, 4.2),
        (411, "Haaland", "FWD", 13, 158, 6.5),
    ]
    for p in starters:
        add_player(*p)

    # Cheapest regular-starter bench options in watchlist:
    # GK: £4.4m (44), DEF: £3.8m (38) and £3.9m (39), MID: £4.3m (43) -> 44+38+39+43 = 164 (£16.4m)
    # With 862 + 164 = 1026 (> 1022 budget), Pass 1 is infeasible!
    regular_subs = [
        (501, "RegularGK", "GK", 3, 44, 2.5),
        (502, "RegularDEF1", "DEF", 6, 38, 3.5),
        (503, "RegularDEF2", "DEF", 8, 39, 3.3),
        (504, "RegularMID1", "MID", 9, 43, 4.0),
    ]
    for p in regular_subs:
        add_player(*p)

    # 0-minute bench fodder in bootstrap (not in watchlist, not in predictions_df)
    bootstrap = {
        "elements": [
            {
                "id": 497,
                "web_name": "Dubravka",
                "first_name": "Martin",
                "second_name": "Dubravka",
                "element_type": 1,
                "team": 10,
                "now_cost": 38,
                "status": "a",
                "chance_of_playing_next_round": None,
            },
            {
                "id": 601,
                "web_name": "FodderDEF",
                "first_name": "Cheap",
                "second_name": "FodderDEF",
                "element_type": 2,
                "team": 11,
                "now_cost": 38,
                "status": "a",
                "chance_of_playing_next_round": None,
            },
            {
                "id": 602,
                "web_name": "FodderMID",
                "first_name": "Cheap",
                "second_name": "FodderMID",
                "element_type": 3,
                "team": 15,
                "now_cost": 42,
                "status": "a",
                "chance_of_playing_next_round": None,
            },
            {
                "id": 603,
                "web_name": "InjuredCheapGK",
                "first_name": "Injured",
                "second_name": "GK",
                "element_type": 1,
                "team": 16,
                "now_cost": 37,
                "status": "i",
                "chance_of_playing_next_round": 0,
            },
        ]
    }

    predictions_df = pd.DataFrame(pred_rows)
    gw_data_df = pd.DataFrame(gw_rows)
    watchlist = [p[0] for p in starters] + [p[0] for p in regular_subs]
    forced_lineup = [(p[0], [17]) for p in starters]
    return predictions_df, gw_data_df, watchlist, forced_lineup, bootstrap


def test_free_hit_charges_only_foregone_sales_in_both_pools() -> None:
    predictions, prices, watchlist, starters, bootstrap = _make_gw17_frames()
    market = int(prices["value"].sum())
    for budget, expected_keeper in [(market - 5, 501), (market - 11, 497)]:
        plan = calculate_optimal_free_hit_squad(
            17, budget, predictions, prices, watchlist,
            forced_lineup_players=starters,
            bench_fodder_df=build_free_hit_bench_fodder_df(bootstrap),
            selling_discounts={411: 5},
        )
        assert plan["status"] == "Optimal"
        assert expected_keeper in plan["squad"]
        assert plan["unused_budget"] == 0
        assert plan["squad_cost"] == budget
        assert next(p["cost"] for p in plan["squad_details"]["FWD"] if p["element"] == 411) == 158
    assert prices["value"].sum() == market


def test_future_free_hit_reprices_before_scoring_without_cross_plan_leakage() -> None:
    predictions, prices, squad, starters, bootstrap = _make_gw17_frames()
    plans = FreeHitPlans(
        14, 4, {411: 5, 115: 1}, blocked_gws=[14, 15, 16],
        budget=int(prices["value"].sum()) - 5,
        predictions_df=predictions, gw_data_df=prices, watchlist_players=squad,
        forced_lineup_players=starters, bench_fodder_df=build_free_hit_bench_fodder_df(bootstrap),
    )

    def after_sale(pid: int) -> dict:
        # Back in the permanent squad before the FH, but no longer original.
        solution = {"squads": {1: squad, 2: set(squad) - {pid}, 3: squad}}
        result = plans.for_solution(solution, [17])
        assert result is not None
        return result[17]

    assert after_sale(115)["unused_budget"] == 0
    assert not plans.cache  # The winner still fits exactly.
    cheaper = after_sale(411)
    assert 497 in cheaper["squad"] and 501 not in cheaper["squad"]
    assert cheaper["unused_budget"] == 2
    assert after_sale(411) == cheaper and len(plans.cache) == 1
    assert after_sale(0)["unused_budget"] == 1
    assert 501 in plans.initial[17]["squad"]


def test_pass_1_used_when_regular_starters_fit_budget():
    predictions_df, gw_data_df, watchlist, forced_lineup, bootstrap = _make_gw17_frames()
    fodder_df = build_free_hit_bench_fodder_df(bootstrap)

    # At £103.0m (1030 tenths), regular subs fit (862 + 164 = 1026 <= 1030), so no fodder is used
    res = calculate_optimal_free_hit_squad(
        gw=17,
        budget=1030,
        predictions_df=predictions_df,
        gw_data_df=gw_data_df,
        watchlist_players=watchlist,
        forced_lineup_players=forced_lineup,
        bench_fodder_df=fodder_df,
    )
    assert res["status"] == "Optimal"
    assert 497 not in res["squad"]
    assert 501 in res["squad"]


def test_pass_2_fodder_rescues_tight_budget_and_keeps_playing_subs():
    predictions_df, gw_data_df, watchlist, forced_lineup, bootstrap = _make_gw17_frames()
    fodder_df = build_free_hit_bench_fodder_df(bootstrap)

    # Injured GK (603) must not be in fodder_df
    assert 603 not in set(fodder_df["element"])
    assert 497 in set(fodder_df["element"])

    # Without fodder_df at £102.2m (1022 tenths), solve is Infeasible
    res_no_fodder = calculate_optimal_free_hit_squad(
        gw=17,
        budget=1022,
        predictions_df=predictions_df,
        gw_data_df=gw_data_df,
        watchlist_players=watchlist,
        forced_lineup_players=forced_lineup,
        bench_fodder_df=None,
    )
    assert res_no_fodder["status"] != "Optimal"

    # With fodder_df at £102.2m (1022 tenths), Dubravka (£3.8m) replaces RegularGK (£4.4m)
    # while all 3 regular outfield subs (502, 503, 504) are kept (862 + 38 + 38 + 39 + 43 = 1020 <= 1022)
    res = calculate_optimal_free_hit_squad(
        gw=17,
        budget=1022,
        predictions_df=predictions_df,
        gw_data_df=gw_data_df,
        watchlist_players=watchlist,
        forced_lineup_players=forced_lineup,
        bench_fodder_df=fodder_df,
    )
    assert res["status"] == "Optimal"
    assert len(res["squad"]) == 15
    assert len(res["lineup"]) == 11
    assert 497 in res["squad"]
    assert 497 not in res["lineup"]
    assert {502, 503, 504}.issubset(set(res["squad"]))


def test_zero_minute_forced_player_is_supplemented_and_not_dropped():
    predictions_df, gw_data_df, watchlist, forced_lineup, bootstrap = _make_gw17_frames()
    # Add a 0-minute player to gw_data_df only (absent from predictions_df and watchlist)
    gw_data_df = pd.concat(
        [
            gw_data_df,
            pd.DataFrame(
                [
                    {
                        "element": 777,
                        "name": "ZeroMinStarter",
                        "position": "FWD",
                        "player_team_id": 19,
                        "value": 45,
                        "round": 15,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    # Replace Barry (249) in forced_lineup with ZeroMinStarter (777)
    forced_with_zero_min = [
        (777 if pid == 249 else pid, gws) for pid, gws in forced_lineup
    ]
    res = calculate_optimal_free_hit_squad(
        gw=17,
        budget=1030,
        predictions_df=predictions_df,
        gw_data_df=gw_data_df,
        watchlist_players=watchlist,
        forced_lineup_players=forced_with_zero_min,
    )
    assert res["status"] == "Optimal"
    assert 777 in res["lineup"]


def test_format_solution_rejects_broken_free_hit_week():
    bootstrap = {
        "elements": [
            {
                "id": i,
                "web_name": f"P{i}",
                "element_type": 2,
                "team": 1,
                "now_cost": 50,
            }
            for i in range(1, 16)
        ],
        "teams": [{"id": 1, "short_name": "ARS"}],
    }
    solution = {
        "squads": {1: list(range(1, 16))},
        "lineups": {1: {"starters": [], "bench": list(range(1, 16))}},
        "captains": {1: None},
        "vice_captains": {1: None},
        "chips": {1: ["free_hit"]},
        "transfers": {1: {"in": [], "out": [], "free_transfers": 0, "paid_transfers": 0}},
    }
    class DummySolver:
        T = 1
        predictions = pd.DataFrame(columns=["element", "event", "predicted_points"])

    with pytest.raises(ValueError, match="Free Hit squad for GW17 failed"):
        A._format_solution(
            solution=solution,
            solver=DummySolver(),
            players=pd.DataFrame(columns=["element"]),
            start_gw=17,
            total_points=0.0,
            scenario_name="FH GW17",
            fh_benefits={17: {"status": "Infeasible", "total_points": 0, "squad_details": {}}},
            bootstrap=bootstrap,
        )


def test_main_solver_bench_fodder_fallback_on_wildcard():
    predictions_df, gw_data_df, watchlist, forced_lineup, bootstrap = _make_gw17_frames()
    # Add all players into bootstrap["elements"] so needs_main_pool_bench_fodder sees them
    pos_to_type = {"GK": 1, "DEF": 2, "MID": 3, "FWD": 4}
    full_bootstrap = {"elements": list(bootstrap["elements"])}
    for _, r in gw_data_df.iterrows():
        full_bootstrap["elements"].append(
            {
                "id": int(r["element"]),
                "web_name": r["name"],
                "first_name": r["name"],
                "second_name": "",
                "element_type": pos_to_type[r["position"]],
                "team": int(r["player_team_id"]),
                "now_cost": int(r["value"]),
                "status": "a",
                "chance_of_playing_next_round": None,
            }
        )

    assert not needs_main_pool_bench_fodder(
        start_gw=17,
        planning_horizon=1,
        budget=1030,
        watchlist_players=watchlist,
        bootstrap=full_bootstrap,
        forced_lineup_players=forced_lineup,
    )
    assert needs_main_pool_bench_fodder(
        start_gw=17,
        planning_horizon=1,
        budget=1022,
        watchlist_players=watchlist,
        bootstrap=full_bootstrap,
        forced_lineup_players=forced_lineup,
    )

    # Add fodder GK 497 plus an initial 15-man squad totaling 1022 tenths (e.g. selling RegularDEF1=38
    # + 14 others, or having an unowned expensive starter so the 15-man squad has to fit 1022)
    # Specifically, make Haaland (411, cost 158) unowned and replaced in initial_squad by an owned
    # FWD (701, cost 154), so initial_squad value = 1022 and bank = 0.
    gw_with_fodder = pd.concat(
        [
            gw_data_df,
            pd.DataFrame(
                [
                    {
                        "element": 497,
                        "name": "Dubravka",
                        "position": "GK",
                        "player_team_id": 10,
                        "value": 38,
                        "round": 15,
                    },
                    {
                        "element": 701,
                        "name": "OwnedFWD",
                        "position": "FWD",
                        "player_team_id": 17,
                        "value": 154,
                        "round": 15,
                    },
                ]
            ),
        ],
        ignore_index=True,
    )
    initial_squad = [701 if p == 411 else p for p in watchlist[:15]]
    solver = FPLSolver(
        planning_horizon=1,
        budget=1022,
        bank=0,
        start_gw=17,
        solver_name="HIGHS",
        forced_lineup_players=forced_lineup,
        force_wildcard_gw=17,
        fodder_only_players=[497],
        player_clubs={int(r["element"]): int(r["player_team_id"]) for _, r in gw_with_fodder.iterrows()},
    )
    solver.load_predictions(predictions_df)
    solver.load_player_data(gw_with_fodder, predictions_df, player_subset=watchlist + [497, 701])
    solver.set_initial_squad(initial_squad, available_transfers=1)
    solver.set_chip_state(
        wildcard_first_half=0,
        wildcard_second_half=1,
        bench_boost_first_half=1,
        bench_boost_second_half=1,
    )
    solver.build_model()
    assert solver.solve(time_limit=15)
    sol = solver.extract_solution()
    assert 497 in sol["squads"][1]
    assert 497 in sol["lineups"][1]["bench"]
    assert 497 not in sol["lineups"][1]["starters"]
    assert {502, 503, 504}.issubset(set(sol["lineups"][1]["bench"]))
    # Reported objective_value must be pure expected points (50.9 + 6.5 = 57.4) with fodder penalty stripped
    assert round(sol["objective_value"], 1) == 57.4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
