"""Top-3 next-GW options (`result["alternatives"]`) in `api_server._optimize_inner`.

Verifies:
1. Roll in GW1 -> 0 alternatives generated.
2. 1 sub in GW1 -> Option 2 blocks bought player #1 for 3 GWs; Option 3 blocks both #1 and Option 2's buy for 3 GWs.
3. 2 subs in GW1 -> Option 2 blocks first bought player for 3 GWs; Option 3 blocks second bought player for 3 GWs.
4. 3 subs in GW1 -> Option 2 blocks 2 of 3 bought players; Option 3 blocks a different 2 of 3 bought players.
5. 4+ subs in GW1 -> Option 2 blocks 3 bought players; Option 3 blocks a different 3 bought players.
6. User-forced players in GW1..3 are never blocked when generating alternatives.
7. Chips in Option 2 and Option 3 are locked to the exact same gameweeks as Run 1.
8. A player blocked for the next 3 GWs (`start_gw .. start_gw + 2`) may still be bought in `start_gw + 3`.
"""

import asyncio
import os
import sys
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import api_server  # noqa: E402
from api_server import ForcedSquadEntry, OptimizeRequest, SellingPriceEntry  # noqa: E402

START_GW = 10
HORIZON = 5

GKS = [101, 102]
DEFS = [103, 104, 105, 106, 107]
MIDS = [108, 109, 110, 111, 112]
FWDS = [113, 114, 115]
SQUAD = GKS + DEFS + MIDS + FWDS

# Candidate DEF replacements ranked by xP
CAND_DEFS = [201, 202, 203, 204, 205, 206, 207, 208]
ALL_PLAYERS = SQUAD + CAND_DEFS

POS_MAP = (
    {p: 1 for p in GKS}
    | {p: 2 for p in DEFS + CAND_DEFS}
    | {p: 3 for p in MIDS}
    | {p: 4 for p in FWDS}
)


def _mock_bootstrap() -> dict:
    elements = []
    for idx, pid in enumerate(ALL_PLAYERS):
        elements.append({
            "id": pid,
            "first_name": "Player",
            "second_name": str(pid),
            "web_name": f"P{pid}",
            "element_type": POS_MAP[pid],
            "now_cost": 50,
            "cost_change_start": 0,
            "team": (idx % 15) + 1,
            "status": "a",
            "chance_of_playing_next_round": 100,
            "news": "",
        })
    events = [
        {
            "id": gw,
            "is_current": gw == START_GW - 1,
            "is_next": gw == START_GW,
            "finished": gw < START_GW,
            "deadline_time": f"2026-10-{gw:02d}T10:00:00Z",
        }
        for gw in range(1, 20)
    ]
    teams = [{"id": t, "name": f"Club{t}", "short_name": f"C{t:02d}"} for t in range(1, 21)]
    return {"elements": elements, "events": events, "teams": teams}


def _mock_gw_data() -> pd.DataFrame:
    rows = []
    for idx, pid in enumerate(ALL_PLAYERS):
        pos_str = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}[POS_MAP[pid]]
        for gw in range(START_GW - 3, START_GW):
            rows.append({
                "element": pid,
                "name": f"Player {pid}",
                "position": pos_str,
                "team": (idx % 15) + 1,
                "value": 50,
                "round": gw,
                "minutes": 90,
                "total_points": 5,
            })
    return pd.DataFrame(rows)


def _mock_fixtures() -> pd.DataFrame:
    rows = []
    for gw in range(START_GW, START_GW + HORIZON + 2):
        for t in range(1, 16, 2):
            rows.append({
                "event": gw,
                "team_h": t,
                "team_a": t + 1,
                "finished": False,
            })
    return pd.DataFrame(rows)


def _run_with_predictions(pred_df: pd.DataFrame, **req_kwargs) -> dict:
    boot = _mock_bootstrap()
    gw_df = _mock_gw_data()
    fix_df = _mock_fixtures()

    req = OptimizeRequest(
        team_id=999999,
        squad=list(SQUAD),
        total_budget=100.0,
        bank=25.0,
        selling_prices=[SellingPriceEntry(player=pid, selling_value=5.0) for pid in SQUAD],
        planning_horizon=HORIZON,
        display_horizon=HORIZON,
        solver="highs",
        **req_kwargs,
    )

    with (
        patch.object(api_server.api, "fetch_bootstrap_data", return_value=boot),
        patch.object(
            api_server.api,
            "detect_chips_used",
            return_value={
                "wildcards_used": 1,
                "free_hits_used": 1,
                "bench_boost_used": 1,
                "triple_captain_used": 1,
                "wildcards_used_first_half": 1,
                "free_hits_used_first_half": 1,
                "bench_boost_used_first_half": 1,
                "triple_captain_used_first_half": 1,
            },
        ),
        patch.object(api_server.api, "detect_current_gw", return_value=START_GW),
        patch.object(api_server.api, "detect_current_season", return_value="2026-27"),
        patch.object(api_server.proxy_predict, "should_use_proxy", return_value=False),
        patch.object(api_server, "_get_gw_data", return_value=gw_df),
        patch.object(api_server.api, "fetch_current_fixtures", return_value=fix_df),
        patch.object(api_server, "_predictions_from_supabase", return_value=(pred_df.copy(), START_GW - 1)),
        patch.object(api_server, "_eligibility_config", return_value=dict(api_server.ELIGIBILITY_DEFAULTS)),
        patch.object(api_server, "create_watchlist", return_value=list(ALL_PLAYERS)),
        patch.object(api_server, "apply_price_bucket_filter", side_effect=lambda wl, *a, **kw: list(wl)),
        patch.object(
            api_server,
            "_solver_policy",
            return_value={
                "solve_gameweeks": HORIZON,
                "display_gameweeks": HORIZON,
                "wildcard_rate": 1.5,
                "free_hit_rate": 0.2,
                "hit_xp_threshold": 2.0,
            },
        ),
    ):
        return asyncio.run(api_server._optimize_inner(req))


def _build_preds(weak_defs: list[int], cand_scores: dict[int, float]) -> pd.DataFrame:
    rows = []
    for gw in range(START_GW, START_GW + HORIZON):
        for pid in ALL_PLAYERS:
            if pid in weak_defs:
                pts = 1.0
            elif pid in cand_scores:
                pts = cand_scores[pid]
            else:
                pts = 4.5
            rows.append({"element": pid, "event": gw, "predicted_points": pts})
    return pd.DataFrame(rows)


def test_roll_produces_no_alternatives():
    # All owned players score 6.0, candidates score 3.0 -> optimal is to roll in GW1
    preds = _build_preds(weak_defs=[], cand_scores={c: 3.0 for c in CAND_DEFS})
    res = _run_with_predictions(preds, free_transfers=1, use_chips=False)
    gw0 = res["gameweeks"][0]
    assert gw0["transfers_in"] == []
    assert res["alternatives"] == []


def test_gw1_wildcard_produces_no_alternatives():
    preds = _build_preds(
        weak_defs=[103, 104, 105, 106],
        cand_scores={201: 9.5, 202: 9.0, 203: 8.5, 204: 8.0, 205: 7.5, 206: 7.0, 207: 6.5, 208: 6.0},
    )
    res = _run_with_predictions(
        preds,
        free_transfers=1,
        use_chips=True,
        wildcards_used=0,
        force_wildcard_gw=START_GW,
    )
    gw0 = res["gameweeks"][0]
    assert gw0["chip"] == "wildcard"
    assert len(gw0["transfers_in"]) >= 4
    assert res["alternatives"] == []


def test_one_sub_sequential_alternatives_and_3gw_ban():
    # 1 weak DEF (103), 1 FT -> Run 1 buys 201 (9.0), Opt 2 blocks 201 for 3 GWs and buys 202 (8.5),
    # Opt 3 blocks [201, 202] for 3 GWs and buys 203 (8.0).
    preds = _build_preds(
        weak_defs=[103],
        cand_scores={201: 9.0, 202: 8.5, 203: 8.0, 204: 3.0, 205: 3.0, 206: 3.0, 207: 3.0, 208: 3.0},
    )
    res = _run_with_predictions(preds, free_transfers=1, use_chips=False)
    gw0_in = [p["id"] for p in res["gameweeks"][0]["transfers_in"]]
    assert gw0_in == [201]

    alts = res["alternatives"]
    assert len(alts) == 2

    opt2, opt3 = alts[0], alts[1]
    assert [p["id"] for p in opt2["blocked_players"]] == [201]
    assert opt2["blocked_gws"] == [START_GW, START_GW + 1, START_GW + 2]
    assert [p["id"] for p in opt2["gameweeks"][0]["transfers_in"]] == [202]
    # Verify 201 is not in Opt 2's squad during the first 3 GWs
    for i in range(3):
        squad_i = {p["id"] for p in opt2["gameweeks"][i]["starters"] + opt2["gameweeks"][i]["bench"]}
        assert 201 not in squad_i

    assert [p["id"] for p in opt3["blocked_players"]] == [201, 202]
    assert [p["id"] for p in opt3["gameweeks"][0]["transfers_in"]] == [203]
    for i in range(3):
        squad_i = {p["id"] for p in opt3["gameweeks"][i]["starters"] + opt3["gameweeks"][i]["bench"]}
        assert 201 not in squad_i and 202 not in squad_i


def test_two_subs_parallel_alternatives():
    # 2 weak DEFs (103, 104), 2 FTs -> Run 1 buys 201 & 202.
    # Opt 2 blocks 201 (buys 202 & 203), Opt 3 blocks 202 (buys 201 & 203).
    preds = _build_preds(
        weak_defs=[103, 104],
        cand_scores={201: 9.0, 202: 8.5, 203: 8.0, 204: 7.5, 205: 3.0, 206: 3.0, 207: 3.0, 208: 3.0},
    )
    res = _run_with_predictions(preds, free_transfers=2, use_chips=False)
    gw0_in = {p["id"] for p in res["gameweeks"][0]["transfers_in"]}
    assert gw0_in == {201, 202}

    alts = res["alternatives"]
    assert len(alts) == 2
    opt2_in = {p["id"] for p in alts[0]["gameweeks"][0]["transfers_in"]}
    opt3_in = {p["id"] for p in alts[1]["gameweeks"][0]["transfers_in"]}
    assert opt2_in == {202, 203}
    assert opt3_in == {201, 203}


def test_three_subs_blocks_two_out_of_three():
    preds = _build_preds(
        weak_defs=[103, 104, 105],
        cand_scores={201: 9.0, 202: 8.5, 203: 8.0, 204: 7.5, 205: 7.0, 206: 6.5, 207: 3.0, 208: 3.0},
    )
    res = _run_with_predictions(preds, free_transfers=3, use_chips=False)
    gw0_in = {p["id"] for p in res["gameweeks"][0]["transfers_in"]}
    assert gw0_in == {201, 202, 203}

    alts = res["alternatives"]
    assert len(alts) == 2
    b2 = {p["id"] for p in alts[0]["blocked_players"]}
    b3 = {p["id"] for p in alts[1]["blocked_players"]}
    assert len(b2) == 2 and b2.issubset(gw0_in)
    assert len(b3) == 2 and b3.issubset(gw0_in)
    assert b2 != b3


def test_four_subs_blocks_three_players_each():
    preds = _build_preds(
        weak_defs=[103, 104, 105, 106],
        cand_scores={201: 9.5, 202: 9.0, 203: 8.5, 204: 8.0, 205: 7.5, 206: 7.0, 207: 6.5, 208: 6.0},
    )
    res = _run_with_predictions(preds, free_transfers=4, use_chips=False)
    gw0_in = {p["id"] for p in res["gameweeks"][0]["transfers_in"]}
    assert gw0_in == {201, 202, 203, 204}

    alts = res["alternatives"]
    assert len(alts) == 2
    b2 = {p["id"] for p in alts[0]["blocked_players"]}
    b3 = {p["id"] for p in alts[1]["blocked_players"]}
    assert len(b2) == 3 and b2.issubset(gw0_in)
    assert len(b3) == 3 and b3.issubset(gw0_in)
    assert b2 != b3


def test_user_forced_player_is_never_blocked():
    # User forces 204 into squad in START_GW, and has 1 FT -> Run 1 buys 204 (forced).
    # Because the only transfer in was forced by the user, no alternatives should block 204!
    preds = _build_preds(
        weak_defs=[103],
        cand_scores={201: 9.0, 202: 8.5, 203: 8.0, 204: 7.0, 205: 3.0, 206: 3.0, 207: 3.0, 208: 3.0},
    )
    res = _run_with_predictions(
        preds,
        free_transfers=1,
        use_chips=False,
        forced_squad=[ForcedSquadEntry(player=204, gameweeks=[START_GW])],
    )
    gw0_in = [p["id"] for p in res["gameweeks"][0]["transfers_in"]]
    assert gw0_in == [204]
    assert res["alternatives"] == []


def test_chips_pinned_identically_and_buy_allowed_after_3gw_ban():
    # Give 201 a huge spike in START_GW + 3 (GW13) so that even when 201 is blocked in
    # GW10..12, Option 2 can buy 201 in GW13 once the 3-GW block expires.
    preds = _build_preds(
        weak_defs=[103],
        cand_scores={201: 9.0, 202: 8.5, 203: 8.0, 204: 3.0, 205: 3.0, 206: 3.0, 207: 3.0, 208: 3.0},
    )
    preds.loc[(preds["element"] == 201) & (preds["event"] >= START_GW + 3), "predicted_points"] = 20.0

    res = _run_with_predictions(
        preds,
        free_transfers=1,
        use_chips=True,
        wildcards_used=0,
        bench_boost_used=0,
        triple_captain_used=0,
        force_bench_boost_gw=START_GW + 1,
        force_triple_captain_gw=START_GW + 2,
        force_wildcard_gw=START_GW + 4,
    )
    run1_chips = [(g["gw"], g["chip"]) for g in res["gameweeks"]]
    alts = res["alternatives"]
    assert len(alts) == 2
    for alt in alts:
        alt_chips = [(g["gw"], g["chip"]) for g in alt["gameweeks"]]
        assert alt_chips == run1_chips, f"Expected chips {run1_chips}, got {alt_chips}"

    # Verify 201 is banned in GW10..12 in Option 2, and then bought in GW13 (START_GW + 3)!
    opt2 = alts[0]
    for i in range(3):
        squad_i = {p["id"] for p in opt2["gameweeks"][i]["starters"] + opt2["gameweeks"][i]["bench"]}
        assert 201 not in squad_i
    gw13_in = [p["id"] for p in opt2["gameweeks"][3]["transfers_in"]]
    assert 201 in gw13_in


if __name__ == "__main__":
    test_roll_produces_no_alternatives()
    test_gw1_wildcard_produces_no_alternatives()
    test_one_sub_sequential_alternatives_and_3gw_ban()
    test_two_subs_parallel_alternatives()
    test_three_subs_blocks_two_out_of_three()
    test_four_subs_blocks_three_players_each()
    test_user_forced_player_is_never_blocked()
    test_chips_pinned_identically_and_buy_allowed_after_3gw_ban()
    print("All top-3 alternatives tests passed!")
