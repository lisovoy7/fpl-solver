"""Live bootstrap prices must drive all solver cash-flow math.

Regression tests for the mid-week price-change discrepancy where `player_gw_history.value`
still reflected last gameweek's prices (e.g. GW15) while `_resolve_money` and
`_format_solution` used today's `bootstrap.elements[].now_cost` (e.g. GW16).
"""

import asyncio
import os
import sys
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import api_server  # noqa: E402
from api_server import OptimizeRequest, SellingPriceEntry  # noqa: E402
from fpl import api  # noqa: E402
from fpl.free_hit import calculate_optimal_free_hit_squad  # noqa: E402

START_GW = 16
HORIZON = 3

GKS = [101, 102]
# 103 = Thomas (fell 40 -> 39), 104 = Gabriel (rose 82 -> 83, selling 81)
DEFS = [103, 104, 105, 106, 107]
MIDS = [108, 109, 110, 111, 112]
# 113 = Jackson (71)
FWDS = [113, 114, 115]
SQUAD = GKS + DEFS + MIDS + FWDS

# Candidate targets:
# 201 = Kadioglu (43), 202 = Unaffordable DEF (44), 203 = Hill-like DEF (59),
# 204 = Evanilson (fell 68 -> 67)
CANDS = [201, 202, 203, 204]
ALL_PLAYERS = SQUAD + CANDS

POS_MAP = (
    {p: 1 for p in GKS}
    | {p: 2 for p in DEFS + [201, 202, 203]}
    | {p: 3 for p in MIDS}
    | {p: 4 for p in FWDS + [204]}
)


def _make_fixtures(
    gw15_prices: dict[int, int],
    live_prices: dict[int, int],
    selling_prices: dict[int, float],
    xp_overrides: dict[int, float],
):
    elements = []
    for idx, pid in enumerate(ALL_PLAYERS):
        elements.append({
            "id": pid,
            "first_name": "Player",
            "second_name": str(pid),
            "web_name": f"P{pid}",
            "element_type": POS_MAP[pid],
            "now_cost": live_prices.get(pid, 50),
            "cost_change_start": 0,
            "team": (idx % 15) + 1,
            "status": "a",
            "chance_of_playing_next_round": 100,
            "news": "",
            "selected_by_percent": "10.0",
        })
    events = [
        {
            "id": gw,
            "is_current": gw == START_GW - 1,
            "is_next": gw == START_GW,
            "finished": gw < START_GW,
            "deadline_time": f"2026-12-{min(gw, 28):02d}T10:00:00Z",
        }
        for gw in range(1, 25)
    ]
    teams = [{"id": t, "name": f"Club{t}", "short_name": f"C{t:02d}"} for t in range(1, 21)]
    bootstrap = {"elements": elements, "events": events, "teams": teams}

    gw_rows = []
    for idx, pid in enumerate(ALL_PLAYERS):
        pos_str = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}[POS_MAP[pid]]
        for gw in range(START_GW - 3, START_GW):
            gw_rows.append({
                "element": pid,
                "name": f"Player {pid}",
                "position": pos_str,
                "team": (idx % 15) + 1,
                "value": gw15_prices.get(pid, 50),
                "round": gw,
                "GW": gw,
                "minutes": 90,
                "total_points": 4,
            })
    gw_data = pd.DataFrame(gw_rows)

    pred_rows = []
    for idx, pid in enumerate(ALL_PLAYERS):
        pos_str = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}[POS_MAP[pid]]
        base_xp = xp_overrides.get(pid, 3.0)
        for gw in range(START_GW, START_GW + HORIZON):
            pred_rows.append({
                "element": pid,
                "name": f"Player {pid}",
                "position": pos_str,
                "player_team_id": (idx % 15) + 1,
                "event": gw,
                "GW": gw,
                "predicted_points": base_xp,
                "hist_games": 5,
            })
    predictions = pd.DataFrame(pred_rows)

    fix_rows = []
    for gw in range(START_GW, START_GW + HORIZON):
        for t in range(1, 16, 2):
            fix_rows.append({
                "id": gw * 100 + t,
                "event": gw,
                "team_h": t,
                "team_a": t + 1,
                "finished": False,
                "kickoff_time": f"2026-12-{min(gw, 28):02d}T15:00:00Z",
            })
    fixtures = pd.DataFrame(fix_rows)

    selling_list = [
        SellingPriceEntry(player=pid, selling_value=selling_prices.get(pid, live_prices.get(pid, 50) / 10))
        for pid in SQUAD
    ]
    return bootstrap, gw_data, predictions, fixtures, selling_list


def _run_optimize(bootstrap, gw_data, predictions, fixtures, req: OptimizeRequest) -> dict:
    detected_chips = {
        "wildcards_used": 1,
        "free_hits_used": 1,
        "bench_boost_used": 1,
        "triple_captain_used": 1,
        "wildcards_used_first_half": 1,
        "wildcards_used_second_half": 0,
        "free_hits_used_first_half": 1,
        "free_hits_used_second_half": 0,
        "bench_boost_used_first_half": 1,
        "bench_boost_used_second_half": 0,
        "triple_captain_used_first_half": 1,
        "triple_captain_used_second_half": 0,
        "free_hit_gws": [],
    }
    with (
        patch.object(api_server.api, "fetch_bootstrap_data", return_value=bootstrap),
        patch.object(api_server.api, "detect_chips_used", return_value=detected_chips),
        patch.object(api_server.api, "detect_current_gw", return_value=START_GW),
        patch.object(api_server.api, "detect_current_season", return_value="2026-27"),
        patch.object(api_server.api, "fetch_current_fixtures", return_value=fixtures),
        patch.object(api_server.proxy_predict, "should_use_proxy", return_value=False),
        patch.object(api_server, "_use_fast_http_supabase", return_value=False),
        patch.object(api_server, "_get_gw_data", return_value=gw_data),
        patch.object(api_server, "_predictions_from_supabase", return_value=(predictions.copy(), START_GW - 1)),
        patch.object(api_server, "apply_price_bucket_filter", side_effect=lambda wl, *a, **kw: list(wl)),
        patch.object(api_server, "_global_points_multipliers", return_value=[]),
        patch.object(api_server, "_apply_gw_point_overrides", side_effect=lambda p, *a, **kw: p),
        patch.object(api_server, "_zero_suspended_predictions", side_effect=lambda p, *a, **kw: (p, [])),
        patch.object(api_server, "_eligibility_config", return_value={
            "min_hist_pct": 0.0,
            "max_hist_window": 6,
            "min_minutes": 1,
            "absent_streak_games": 0,
            "present_streak_games": 0,
            "extra_players": [],
        }),
        patch.object(api_server, "_solver_policy", return_value={
            "solve_gameweeks": HORIZON,
            "display_gameweeks": HORIZON,
            "wildcard_rate": 1.5,
            "free_hit_rate": 0.2,
            "hit_xp_threshold": 2.0,
        }),
    ):
        return asyncio.run(api_server._optimize_inner(req))


def test_free_hit_budget_and_reversion_in_api() -> None:
    # 104 has risen £0.4m above his sale value. Retain him and swap a
    # £5.0m defender for a £5.6m defender with £0.8m in the bank.
    boot, data, preds, fixtures, selling = _make_fixtures(
        {}, {104: 54, 201: 56}, {104: 5.0}, {},
    )
    target = (set(SQUAD) - {103}) | {201}
    for chip in ("free_hit", "wildcard"):
        req = OptimizeRequest(
            team_id=999999, planning_horizon=3, display_horizon=3,
            solver="highs", free_transfers=2, use_chips=True, squad=SQUAD,
            selling_prices=selling, bank=0.8, total_budget=75.8,
            free_hits_used=0 if chip == "free_hit" else 2,
            wildcards_used=0 if chip == "wildcard" else 2,
            no_transfer_gws=[17, 18],
            forced_squad=[{"player": pid, "gameweeks": [16]} for pid in sorted(target)],
            **{f"force_{chip}_gw": 16},
        )
        weeks = _run_optimize(boot, data, preds, fixtures, req)["gameweeks"]
        first = weeks[0]
        assert first["chip"] == chip
        assert {p["id"] for p in first["starters"] + first["bench"]} == target
        if chip == "free_hit":
            assert first["free_hit_bank"] == 0.2
            assert [w["bank"] for w in weeks] == [0.8] * 3
            assert {p["id"] for p in weeks[1]["starters"] + weeks[1]["bench"]} == set(SQUAD)
        else:
            assert [p["id"] for p in first["transfers_out"]] == [103]
            assert [p["id"] for p in first["transfers_in"]] == [201]
            assert [w["bank"] for w in weeks] == [0.2] * 3
            assert "free_hit_bank" not in first
        assert "free_hit_bank" not in weeks[1]


def test_future_locked_free_hit_preserves_required_discount() -> None:
    # Selling 103 for a much better performer would be the best regular move
    # in GW16, but leaves us £0.6m short of the locked GW17 Free Hit.
    boot, data, preds, fixtures, selling = _make_fixtures(
        {}, {103: 56}, {103: 5.0}, {103: 0, 201: 15},
    )
    req = OptimizeRequest(
        team_id=999999, planning_horizon=3, display_horizon=3,
        solver="highs", free_transfers=1, use_chips=True,
        squad=SQUAD, selling_prices=selling, bank=0, total_budget=75,
        free_hits_used=0, wildcards_used=2, force_free_hit_gw=17,
        forced_squad=[{"player": pid, "gameweeks": [17]} for pid in SQUAD],
    )
    result = _run_optimize(boot, data, preds, fixtures, req)
    for plan in [result, *result.get("alternatives", [])]:
        before, free_hit, _ = plan["gameweeks"]
        assert 103 not in {p["id"] for p in before["transfers_out"]}
        assert free_hit["free_hit_bank"] == 0
        assert {p["id"] for p in free_hit["starters"] + free_hit["bench"]} == set(SQUAD)


def test_apply_live_prices_updates_values_without_mutating_cache():
    gw_data = pd.DataFrame([
        {"element": 173, "round": 14, "value": 40},
        {"element": 173, "round": 15, "value": 40},
        {"element": 79, "round": 15, "value": 68},
        {"element": 4, "round": 15, "value": 82},
        {"element": 999, "round": 15, "value": 55},  # absent from bootstrap
    ])
    bootstrap = {
        "elements": [
            {"id": 173, "now_cost": 39},
            {"id": 79, "now_cost": 67},
            {"id": 4, "now_cost": 83},
            {"id": 500, "now_cost": 0},  # invalid zero cost ignored
        ]
    }

    updated = api.apply_live_prices(gw_data, bootstrap)

    # Original cached DataFrame is untouched
    assert gw_data.loc[gw_data["element"] == 173, "value"].tolist() == [40, 40]
    assert gw_data.loc[gw_data["element"] == 79, "value"].tolist() == [68]

    # Updated DataFrame carries live prices and preserves fallback for unknown IDs
    assert updated.loc[updated["element"] == 173, "value"].tolist() == [39, 39]
    assert updated.loc[updated["element"] == 79, "value"].tolist() == [67]
    assert updated.loc[updated["element"] == 4, "value"].tolist() == [83]
    assert updated.loc[updated["element"] == 999, "value"].tolist() == [55]


def test_owned_player_price_fall_blocks_unaffordable_buy_and_reports_exact_bank():
    """Thomas fell £4.0m -> £3.9m with £0.4m bank:
    - Kadioglu (£4.3m) must leave £0.0m (not £0.1m).
    - A £4.4m defender with higher xP must NOT be bought (unaffordable at live prices).
    """
    gw15_prices = {103: 40, 201: 43, 202: 44}
    live_prices = {103: 39, 201: 43, 202: 44}
    selling_prices = {103: 3.9}
    xp = {
        103: 1.0,
        104: 15.0,
        105: 15.0,
        106: 15.0,
        107: 15.0,
        201: 12.0,  # affordable at £4.3m (0.4 + 3.9 - 4.3 = 0.0)
        202: 14.0,  # unaffordable via 103 at £4.4m (0.4 + 3.9 - 4.4 = -0.1), and worse than keeping 104-107 (15.0)
        203: 0.5,
        204: 0.5,
    }
    bootstrap, gw_data, predictions, fixtures, selling_list = _make_fixtures(
        gw15_prices, live_prices, selling_prices, xp
    )
    total_budget = round(sum(e.selling_value for e in selling_list) + 0.4, 1)
    req = OptimizeRequest(
        team_id=2437541,
        planning_horizon=HORIZON,
        display_horizon=HORIZON,
        solver="highs",
        free_transfers=1,
        use_chips=False,
        squad=SQUAD,
        bank=0.4,
        total_budget=total_budget,
        selling_prices=selling_list,
    )
    res = _run_optimize(bootstrap, gw_data, predictions, fixtures, req)
    gw16 = res["gameweeks"][0]
    in_ids = [p["id"] for p in gw16["transfers_in"]]
    out_ids = [p["id"] for p in gw16["transfers_out"]]

    assert out_ids == [103]
    assert in_ids == [201], f"Expected Kadioglu (201), not unaffordable 202; got {in_ids}"
    assert gw16["bank"] == 0.0, f"Expected £0.0m bank after Thomas(3.9)->Kadioglu(4.3), got {gw16['bank']}"


def test_target_price_fall_credits_exact_bank():
    """Evanilson fell £6.8m -> £6.7m; selling Jackson (£7.1m) with £0.4m bank
    must leave £0.8m (not £0.7m).
    """
    gw15_prices = {113: 71, 204: 68}
    live_prices = {113: 71, 204: 67}
    selling_prices = {113: 7.1}
    xp = {
        113: 1.0,
        204: 18.0,  # Evanilson
        201: 0.5,
        202: 0.5,
        203: 0.5,
    }
    bootstrap, gw_data, predictions, fixtures, selling_list = _make_fixtures(
        gw15_prices, live_prices, selling_prices, xp
    )
    total_budget = round(sum(e.selling_value for e in selling_list) + 0.4, 1)
    req = OptimizeRequest(
        team_id=2437541,
        planning_horizon=HORIZON,
        display_horizon=HORIZON,
        solver="highs",
        free_transfers=1,
        use_chips=False,
        squad=SQUAD,
        bank=0.4,
        total_budget=total_budget,
        selling_prices=selling_list,
    )
    res = _run_optimize(bootstrap, gw_data, predictions, fixtures, req)
    gw16 = res["gameweeks"][0]
    in_ids = [p["id"] for p in gw16["transfers_in"]]
    out_ids = [p["id"] for p in gw16["transfers_out"]]

    assert out_ids == [113]
    assert in_ids == [204]
    assert gw16["bank"] == 0.8, f"Expected £0.8m bank after Jackson(7.1)->Evanilson(6.7), got {gw16['bank']}"


def test_owned_player_price_rise_preserves_selling_price():
    """Gabriel rose £8.2m -> £8.3m (selling £8.1m); selling him for an unchanged £5.9m DEF
    with £0.4m bank must leave £2.6m (not £2.5m from 8.2 - 0.2 discount = 8.0).
    """
    gw15_prices = {104: 82, 203: 59}
    live_prices = {104: 83, 203: 59}
    selling_prices = {104: 8.1}
    xp = {
        104: 0.5,
        203: 18.0,
        201: 0.5,
        202: 0.5,
        204: 0.5,
    }
    bootstrap, gw_data, predictions, fixtures, selling_list = _make_fixtures(
        gw15_prices, live_prices, selling_prices, xp
    )
    total_budget = round(sum(e.selling_value for e in selling_list) + 0.4, 1)
    req = OptimizeRequest(
        team_id=2437541,
        planning_horizon=HORIZON,
        display_horizon=HORIZON,
        solver="highs",
        free_transfers=1,
        use_chips=False,
        squad=SQUAD,
        bank=0.4,
        total_budget=total_budget,
        selling_prices=selling_list,
    )
    res = _run_optimize(bootstrap, gw_data, predictions, fixtures, req)
    gw16 = res["gameweeks"][0]
    in_ids = [p["id"] for p in gw16["transfers_in"]]
    out_ids = [p["id"] for p in gw16["transfers_out"]]

    assert out_ids == [104]
    assert in_ids == [203]
    assert gw16["bank"] == 2.6, f"Expected £2.6m bank after Gabriel(sell 8.1)->P203(5.9), got {gw16['bank']}"


def test_free_hit_uses_live_prices():
    """Free Hit must price a player who fell 68 -> 67 at 67, not stale 68."""
    gw15_prices = {204: 68}
    live_prices = {204: 67}
    bootstrap, gw_data, predictions, _, _ = _make_fixtures(
        gw15_prices, live_prices, {}, {204: 25.0}
    )
    live_gw_data = api.apply_live_prices(gw_data, bootstrap)
    # 14 players at 50 (=700) + player 204 at live 67 = 767 exactly (infeasible at stale 68 -> 768)
    fh = calculate_optimal_free_hit_squad(
        gw=START_GW,
        budget=767,
        predictions_df=predictions,
        gw_data_df=live_gw_data,
        watchlist_players=SQUAD + [204],
    )
    assert fh["status"] == "Optimal"
    assert 204 in fh["squad"]
    assert fh["squad_cost"] == 767
