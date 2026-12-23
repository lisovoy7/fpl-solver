"""Tests for `excluded_teams` — blocking new transfers in from specified clubs
across regular transfers, Wildcard, and Free Hit without forcing out already-owned
players from those clubs.

Runnable directly (``python tests/test_excluded_teams.py``) or under pytest.
"""

import asyncio
import os
import sys
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import api_server  # noqa: E402
from fpl.free_hit import FreeHitPlans, build_free_hit_bench_fodder_df  # noqa: E402
from fpl.scenario_runner import build_solver  # noqa: E402
from fpl.solver import FPLSolver  # noqa: E402

START_GW = 18
HORIZON = 3

# 15 owned players (ids 101..115), spread across clubs 1..15.
# Player 108 (MID, club 1) is ALREADY OWNED from club 1.
GKS = [101, 102]
DEFS = [103, 104, 105, 106, 107]
MIDS = [108, 109, 110, 111, 112]
FWDS = [113, 114, 115]
SQUAD = GKS + DEFS + MIDS + FWDS

# Unowned candidates:
# - 201 (MID, club 1 — excluded club, super-high xP so optimizer would definitely buy if allowed)
# - 202 (DEF, club 1 — excluded club, super-high xP)
# - 203 (MID, club 2 — allowed club, solid xP)
# - 204 (DEF, club 3 — allowed club, solid xP)
# - 205 (MID, club 1 — cheap £4.0m fodder from excluded club)
UNOWNED_BLOCKED_MID = 201
UNOWNED_BLOCKED_DEF = 202
UNOWNED_ALLOWED_MID = 203
UNOWNED_ALLOWED_DEF = 204
OWNED_FROM_BLOCKED_CLUB = 108
BLOCKED_CLUB = 1

ALL_PLAYERS = SQUAD + [
    UNOWNED_BLOCKED_MID,
    UNOWNED_BLOCKED_DEF,
    UNOWNED_ALLOWED_MID,
    UNOWNED_ALLOWED_DEF,
]

POSITIONS = (
    {p: "GK" for p in GKS}
    | {p: "DEF" for p in DEFS + [UNOWNED_BLOCKED_DEF, UNOWNED_ALLOWED_DEF]}
    | {p: "MID" for p in MIDS + [UNOWNED_BLOCKED_MID, UNOWNED_ALLOWED_MID]}
    | {p: "FWD" for p in FWDS}
)

CLUBS = {p: (i % 15) + 1 for i, p in enumerate(SQUAD)}
CLUBS[OWNED_FROM_BLOCKED_CLUB] = BLOCKED_CLUB
CLUBS[101] = 2  # keep club 1 strictly for OWNED_FROM_BLOCKED_CLUB + unowned blocked players
CLUBS[UNOWNED_BLOCKED_MID] = BLOCKED_CLUB
CLUBS[UNOWNED_BLOCKED_DEF] = BLOCKED_CLUB
CLUBS[UNOWNED_ALLOWED_MID] = 2
CLUBS[UNOWNED_ALLOWED_DEF] = 3


def _make_players_df(pool):
    return pd.DataFrame(
        {
            "element": pool,
            "name": [f"P{p}" for p in pool],
            "position": [POSITIONS[p] for p in pool],
            "value": [50] * len(pool),
            "team": [CLUBS[p] for p in pool],
        }
    )


def _make_predictions(pool, overrides=None):
    overrides = overrides or {}
    rows = []
    for gw in range(START_GW, START_GW + HORIZON):
        for p in pool:
            pts = overrides.get((p, gw), overrides.get(p, 4.0))
            rows.append(
                {
                    "element": p,
                    "name": f"P{p}",
                    "position": POSITIONS[p],
                    "player_team_id": CLUBS[p],
                    "event": gw,
                    "predicted_points": float(pts),
                    "value": 50.0,
                    "hist_games": 6,
                }
            )
    return pd.DataFrame(rows)


def _make_gw_data(pool):
    rows = []
    for gw in range(START_GW - 6, START_GW):
        for p in pool:
            rows.append(
                {
                    "element": p,
                    "name": f"P{p}",
                    "position": POSITIONS[p],
                    "GW": gw,
                    "minutes": 90,
                    "value": 50.0,
                    "was_unavailable": False,
                }
            )
    return pd.DataFrame(rows)


def _make_bootstrap(pool, extra_elements=None):
    el_type = {"GK": 1, "DEF": 2, "MID": 3, "FWD": 4}
    elements = [
        {
            "id": p,
            "web_name": f"P{p}",
            "first_name": "Player",
            "second_name": str(p),
            "element_type": el_type[POSITIONS[p]],
            "team": CLUBS[p],
            "now_cost": 50,
            "cost_change_start": 0,
            "status": "a",
        }
        for p in pool
    ]
    if extra_elements:
        elements.extend(extra_elements)
    return {
        "events": [
            {"id": gw, "is_current": gw == START_GW - 1, "is_next": gw == START_GW, "finished": gw < START_GW}
            for gw in range(1, 39)
        ],
        "elements": elements,
        "teams": [{"id": tid, "name": f"Club {tid}", "short_name": f"C{tid:02d}"} for tid in range(1, 21)],
    }


def test_no_buy_players_allows_keeping_owned_but_blocks_rebuy_regular_and_wildcard():
    """An owned player from an excluded team can be kept, or sold, but once sold
    cannot be transferred back in — on regular transfers OR on a Wildcard — under
    both CBC and HiGHS."""
    for solver_name in ("HIGHS", "CBC"):
        # Scenario A: owned player from blocked club is strong -> must be KEPT (not forced out)
        preds_keep = _make_predictions(
            ALL_PLAYERS,
            overrides={
                OWNED_FROM_BLOCKED_CLUB: 12.0,
                UNOWNED_ALLOWED_MID: 6.0,
            },
        )
        pool_without_unowned_blocked = [
            p for p in ALL_PLAYERS if p not in (UNOWNED_BLOCKED_MID, UNOWNED_BLOCKED_DEF)
        ]
        solver = FPLSolver(
            solver_name=solver_name,
            planning_horizon=HORIZON,
            budget=1000,
            start_gw=START_GW,
            no_buy_players=[OWNED_FROM_BLOCKED_CLUB],
        )
        solver.load_predictions(preds_keep)
        solver.players = _make_players_df(pool_without_unowned_blocked)
        solver.set_initial_squad(list(SQUAD), available_transfers=1)
        solver.set_chip_state(wildcard_first_half=1, wildcard_second_half=1)
        solver.build_model()
        assert solver.solve(time_limit=30), f"{solver_name}: keep scenario must be feasible"
        sol = solver.extract_solution()
        for t in range(1, HORIZON + 1):
            assert OWNED_FROM_BLOCKED_CLUB in sol["squads"][t], (
                f"{solver_name}: owned player from excluded team should be kept in t={t}"
            )

        # Scenario B: owned player scores 0 in GW1 (incentivizing a sale in GW1), then 40 in GW2 & GW3,
        # WITH a Wildcard forced in GW2. If sold in GW1, he MUST NOT be bought back on the GW2 Wildcard!
        preds_sell_rebuy = _make_predictions(
            pool_without_unowned_blocked,
            overrides={
                (OWNED_FROM_BLOCKED_CLUB, START_GW): 0.0,
                (OWNED_FROM_BLOCKED_CLUB, START_GW + 1): 40.0,
                (OWNED_FROM_BLOCKED_CLUB, START_GW + 2): 40.0,
                (UNOWNED_ALLOWED_MID, START_GW): 15.0,
                (UNOWNED_ALLOWED_MID, START_GW + 1): 4.0,
                (UNOWNED_ALLOWED_MID, START_GW + 2): 4.0,
            },
        )
        solver_wc = FPLSolver(
            solver_name=solver_name,
            planning_horizon=HORIZON,
            budget=1000,
            start_gw=START_GW,
            no_buy_players=[OWNED_FROM_BLOCKED_CLUB],
            force_wildcard_gw=START_GW + 1,
        )
        solver_wc.load_predictions(preds_sell_rebuy)
        solver_wc.players = _make_players_df(pool_without_unowned_blocked)
        solver_wc.set_initial_squad(list(SQUAD), available_transfers=1)
        solver_wc.set_chip_state(wildcard_first_half=0, wildcard_second_half=1)
        solver_wc.build_model()
        assert solver_wc.solve(time_limit=30), f"{solver_name}: WC scenario must be feasible"
        sol_wc = solver_wc.extract_solution()
        # Either kept in GW1 (never sold) OR stayed out in GW2 & GW3 — NEVER bought back!
        for t in range(1, HORIZON + 1):
            assert OWNED_FROM_BLOCKED_CLUB not in sol_wc["transfers"][t]["in"], (
                f"{solver_name}: no_buy player {OWNED_FROM_BLOCKED_CLUB} was bought back in t={t}!"
            )


def test_free_hit_excludes_unowned_blocked_club_and_sold_owned_no_buy_player():
    """Free Hit never picks unowned players from excluded teams (including bench fodder),
    allows keeping an owned player from an excluded team if still owned entering the FH GW,
    and blocks picking that player on FH if he was already sold before the FH GW."""
    bootstrap = _make_bootstrap(
        ALL_PLAYERS,
        extra_elements=[
            {
                "id": 999,
                "web_name": "CheapBlockedFodder",
                "first_name": "Cheap",
                "second_name": "Blocked",
                "element_type": 3,
                "team": BLOCKED_CLUB,
                "now_cost": 38,
                "cost_change_start": 0,
                "status": "a",
            }
        ],
    )
    preds = _make_predictions(
        ALL_PLAYERS,
        overrides={
            OWNED_FROM_BLOCKED_CLUB: 15.0,
            UNOWNED_BLOCKED_MID: 30.0,
            UNOWNED_BLOCKED_DEF: 30.0,
            UNOWNED_ALLOWED_MID: 7.0,
            UNOWNED_ALLOWED_DEF: 7.0,
        },
    )
    gw_data = _make_gw_data(ALL_PLAYERS)

    excluded_team_players = api_server._players_in_excluded_teams([BLOCKED_CLUB], bootstrap, preds)
    assert UNOWNED_BLOCKED_MID in excluded_team_players
    assert UNOWNED_BLOCKED_DEF in excluded_team_players
    assert 999 in excluded_team_players
    assert OWNED_FROM_BLOCKED_CLUB in excluded_team_players

    owned_set = set(SQUAD)
    pool_exclude = [p for p in excluded_team_players if p not in owned_set]
    fh_watchlist = [p for p in ALL_PLAYERS if p not in set(pool_exclude)]

    fodder_df = build_free_hit_bench_fodder_df(bootstrap, excluded_players=pool_exclude)
    assert 999 not in set(fodder_df["element"].tolist()), "cheap fodder from excluded club must be excluded"
    assert UNOWNED_BLOCKED_MID not in set(fodder_df["element"].tolist())

    fh_plans = FreeHitPlans(
        start_gw=START_GW,
        planning_horizon=HORIZON,
        budget=1000.0,
        selling_discounts={},
        predictions_df=preds,
        gw_data_df=gw_data,
        watchlist_players=fh_watchlist,
        bench_fodder_df=fodder_df,
        no_buy_players=[OWNED_FROM_BLOCKED_CLUB],
    )

    # Case 1: FH in GW1 (START_GW) — OWNED_FROM_BLOCKED_CLUB is currently owned, so allowed on FH;
    # UNOWNED_BLOCKED_MID / UNOWNED_BLOCKED_DEF must NOT be picked despite 30.0 xP.
    fake_sol_kept = {"squads": {1: list(SQUAD), 2: list(SQUAD), 3: list(SQUAD)}}
    plans_gw1 = fh_plans.for_solution(fake_sol_kept, [START_GW])
    assert plans_gw1 is not None
    fh_sq_1 = set(plans_gw1[START_GW]["squad"])
    assert UNOWNED_BLOCKED_MID not in fh_sq_1
    assert UNOWNED_BLOCKED_DEF not in fh_sq_1
    assert OWNED_FROM_BLOCKED_CLUB in fh_sq_1

    # Case 2: OWNED_FROM_BLOCKED_CLUB was SOLD in GW1 (not in squads[1]), then FH in GW2 (START_GW + 1).
    # FreeHitPlans must re-solve FH GW2 excluding him so he is NOT re-bought on Free Hit.
    squad_after_sale = [UNOWNED_ALLOWED_MID if p == OWNED_FROM_BLOCKED_CLUB else p for p in SQUAD]
    fake_sol_sold = {"squads": {1: squad_after_sale, 2: squad_after_sale, 3: squad_after_sale}}
    plans_gw2 = fh_plans.for_solution(fake_sol_sold, [START_GW + 1])
    assert plans_gw2 is not None
    fh_sq_2 = set(plans_gw2[START_GW + 1]["squad"])
    assert OWNED_FROM_BLOCKED_CLUB not in fh_sq_2, "sold no-buy player must not be re-bought on later FH"
    assert UNOWNED_BLOCKED_MID not in fh_sq_2
    assert UNOWNED_BLOCKED_DEF not in fh_sq_2


def test_players_in_excluded_teams_prefers_bootstrap_club_over_stale_predictions():
    """If a player moved clubs in live bootstrap, bootstrap wins over stale predictions."""
    bootstrap = {
        "elements": [
            {"id": 500, "team": 2},  # moved AWAY from club 1 to club 2
            {"id": 501, "team": 1},  # moved TO club 1 from club 3
        ]
    }
    stale_preds = pd.DataFrame(
        [
            {"element": 500, "player_team_id": 1},
            {"element": 501, "player_team_id": 3},
            {"element": 502, "player_team_id": 1},  # absent from bootstrap -> falls back to predictions
        ]
    )
    matched = api_server._players_in_excluded_teams([1], bootstrap, stale_preds)
    assert 500 not in matched, "player who left excluded club in bootstrap must not be excluded"
    assert 501 in matched, "player who joined excluded club in bootstrap must be excluded"
    assert 502 in matched, "player missing from bootstrap should fall back to predictions"


def test_optimize_inner_end_to_end_excluded_teams_regular_wc_fh():
    """Full `_optimize_inner` run verifying `excluded_teams` blocks unowned players from
    the excluded club on regular transfers, Wildcard, Free Hit, and top-3 alternatives,
    beats `extra_players`, and keeps already-owned players from that club."""
    bootstrap = _make_bootstrap(ALL_PLAYERS)
    preds = _make_predictions(
        ALL_PLAYERS,
        overrides={
            OWNED_FROM_BLOCKED_CLUB: 10.0,  # owned from club 1 -> should be kept
            UNOWNED_BLOCKED_MID: 35.0,      # unowned from club 1 -> MUST NOT be bought
            UNOWNED_BLOCKED_DEF: 35.0,      # unowned from club 1 -> MUST NOT be bought
            UNOWNED_ALLOWED_MID: 8.5,       # allowed club -> eligible transfer in
            UNOWNED_ALLOWED_DEF: 8.0,
        },
    )
    gw_data = _make_gw_data(ALL_PLAYERS)
    fixtures = pd.DataFrame([
        {"event": gw, "team_h": t, "team_a": (t % 20) + 1}
        for gw in range(START_GW, START_GW + HORIZON)
        for t in range(1, 21)
    ])

    def _run_req(extra_kwargs):
        req = api_server.OptimizeRequest(
            team_id=12345,
            squad=list(SQUAD),
            total_budget=100.0,
            bank=25.0,
            selling_prices=[{"player": p, "selling_value": 5.0} for p in SQUAD],
            free_transfers=1,
            planning_horizon=HORIZON,
            excluded_teams=[BLOCKED_CLUB],
            extra_players=[UNOWNED_BLOCKED_MID],  # excluded_teams must beat extra_players
            time_limit_per_scenario=15,
            **extra_kwargs,
        )
        with (
            patch.object(api_server.api, "fetch_bootstrap_data", return_value=bootstrap),
            patch.object(api_server.api, "detect_chips_used", return_value={
                "wildcards_used": 0, "free_hits_used": 0,
                "bench_boost_used": 2, "triple_captain_used": 2,
                "free_hit_gws": [],
            }),
            patch.object(api_server.api, "detect_current_gw", return_value=START_GW),
            patch.object(api_server.api, "detect_current_season", return_value="2026-27"),
            patch.object(api_server.api, "fetch_current_fixtures", return_value=fixtures),
            patch.object(api_server, "_use_fast_http_supabase", return_value=False),
            patch.object(api_server.proxy_predict, "should_use_proxy", return_value=False),
            patch.object(api_server, "_get_gw_data", return_value=gw_data),
            patch.object(api_server, "_predictions_from_supabase", return_value=(preds.copy(), START_GW - 1)),
            patch.object(api_server, "_eligibility_config", return_value={
                "min_hist_pct": 0.5, "max_hist_window": 6, "min_minutes": 55,
                "absent_streak_games": 2, "present_streak_games": 2,
                "extra_players": [UNOWNED_BLOCKED_DEF],
            }),
            patch.object(api_server, "_apply_gw_point_overrides", side_effect=lambda p, b: p),
            patch.object(api_server, "_zero_suspended_predictions", side_effect=lambda p, b, f: (p, [])),
            patch.object(api_server, "_solver_policy", return_value={
                "wildcard_rate": 0.0,
                "future_gw_transfer_penalty": 0.0,
                "round_trip_penalty": -2.5,
                "wasted_5ft_penalty": -3.0,
                "hit_xp_threshold": 2.0,
            }),
        ):
            return asyncio.run(api_server._optimize_inner(req))

    def _assert_no_blocked_unowned(res, label):
        for gw_entry in res["gameweeks"]:
            sq_ids = {p["id"] for p in gw_entry["starters"] + gw_entry["bench"]}
            in_ids = {p["id"] for p in gw_entry.get("transfers_in", [])}
            assert UNOWNED_BLOCKED_MID not in sq_ids, f"{label} GW{gw_entry['gw']}: bought blocked MID"
            assert UNOWNED_BLOCKED_DEF not in sq_ids, f"{label} GW{gw_entry['gw']}: bought blocked DEF"
            assert UNOWNED_BLOCKED_MID not in in_ids
            assert UNOWNED_BLOCKED_DEF not in in_ids
        for alt in res.get("alternatives", []):
            for gw_entry in alt["gameweeks"]:
                sq_ids = {p["id"] for p in gw_entry["starters"] + gw_entry["bench"]}
                assert UNOWNED_BLOCKED_MID not in sq_ids, f"{label} alt bought blocked MID"
                assert UNOWNED_BLOCKED_DEF not in sq_ids, f"{label} alt bought blocked DEF"

    # 1) Regular transfers (no chips)
    res_reg = _run_req({"use_chips": False})
    _assert_no_blocked_unowned(res_reg, "regular")
    gw1_sq = {p["id"] for p in res_reg["gameweeks"][0]["starters"] + res_reg["gameweeks"][0]["bench"]}
    assert OWNED_FROM_BLOCKED_CLUB in gw1_sq, "already-owned player from excluded club should stay"

    # 2) Wildcard forced in START_GW
    res_wc = _run_req({"use_chips": True, "force_wildcard_gw": START_GW, "free_hits_used": 2})
    _assert_no_blocked_unowned(res_wc, "wildcard")
    wc_sq = {p["id"] for p in res_wc["gameweeks"][0]["starters"] + res_wc["gameweeks"][0]["bench"]}
    assert OWNED_FROM_BLOCKED_CLUB in wc_sq, "already-owned player from excluded club may stay on WC"

    # 3) Free Hit forced in START_GW
    res_fh = _run_req({"use_chips": True, "force_free_hit_gw": START_GW, "wildcards_used": 2})
    _assert_no_blocked_unowned(res_fh, "free_hit")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS  {name}")
