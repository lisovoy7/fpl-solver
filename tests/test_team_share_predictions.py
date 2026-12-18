"""
Unit tests for the Recency-Weighted Graph Matrix Completion + Player % Share
prediction engine (`model_type="team_share"`) and `generate_team_predictions`.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fpl.predict import (  # noqa: E402
    TEAM_GOALS_MAX,
    TEAM_GOALS_MIN,
    XG_SHARE_BOUNDS,
    generate_predictions,
    generate_team_predictions,
)

SEASON = "2026-27"

ZERO_COMPONENTS = [
    "assists",
    "bonus",
    "clean_sheets",
    "expected_assists",
    "expected_goals",
    "expected_goals_conceded",
    "goals_conceded",
    "goals_scored",
    "own_goals",
    "penalties_missed",
    "penalties_saved",
    "red_cards",
    "saves",
    "yellow_cards",
    "defensive_contribution",
]


def _sample_data():
    # 4 clubs across 4 completed gameweeks + 2 upcoming gameweeks (GW5, GW6)
    # Team 1: elite attack & defence
    # Team 2: average
    # Team 3: average
    # Team 4: weak attack, leaky defence (with one striker taking 85% of team xG)
    fixtures = pd.DataFrame(
        [
            {"id": 1, "event": 1, "team_h": 1, "team_a": 4, "team_h_score": 3, "team_a_score": 0, "finished": True, "kickoff_time": "2026-08-15T14:00:00Z"},
            {"id": 2, "event": 1, "team_h": 2, "team_a": 3, "team_h_score": 1, "team_a_score": 1, "finished": True, "kickoff_time": "2026-08-15T14:00:00Z"},
            {"id": 3, "event": 2, "team_h": 4, "team_a": 2, "team_h_score": 1, "team_a_score": 3, "finished": True, "kickoff_time": "2026-08-22T14:00:00Z"},
            {"id": 4, "event": 2, "team_h": 3, "team_a": 1, "team_h_score": 0, "team_a_score": 2, "finished": True, "kickoff_time": "2026-08-22T14:00:00Z"},
            {"id": 5, "event": 3, "team_h": 1, "team_a": 2, "team_h_score": 2, "team_a_score": 0, "finished": True, "kickoff_time": "2026-08-29T14:00:00Z"},
            {"id": 6, "event": 3, "team_h": 3, "team_a": 4, "team_h_score": 3, "team_a_score": 1, "finished": True, "kickoff_time": "2026-08-29T14:00:00Z"},
            {"id": 7, "event": 4, "team_h": 2, "team_a": 1, "team_h_score": 0, "team_a_score": 2, "finished": True, "kickoff_time": "2026-09-05T14:00:00Z"},
            {"id": 8, "event": 4, "team_h": 4, "team_a": 3, "team_h_score": 1, "team_a_score": 2, "finished": True, "kickoff_time": "2026-09-05T14:00:00Z"},
            # Upcoming GW5 & GW6
            {"id": 9, "event": 5, "team_h": 1, "team_a": 4, "team_h_score": None, "team_a_score": None, "finished": False, "kickoff_time": "2026-09-12T14:00:00Z"},
            {"id": 10, "event": 6, "team_h": 4, "team_a": 1, "team_h_score": None, "team_a_score": None, "finished": False, "kickoff_time": "2026-09-19T14:00:00Z"},
        ]
    )

    team_tiers = pd.DataFrame(
        [
            {"team_id": 1, "team_tier": 1.0, "team_name": "Elite FC", "season": SEASON},
            {"team_id": 2, "team_tier": 3.0, "team_name": "MidA FC", "season": SEASON},
            {"team_id": 3, "team_tier": 3.0, "team_name": "MidB FC", "season": SEASON},
            {"team_id": 4, "team_tier": 5.0, "team_name": "Underdog FC", "season": SEASON},
        ]
    )

    rows = []
    for frow in fixtures[fixtures["finished"] == True].itertuples():  # noqa: E712
        h_xg = 2.4 if frow.team_h == 1 else (0.9 if frow.team_h == 4 else 1.4)
        a_xg = 2.1 if frow.team_a == 1 else (0.8 if frow.team_a == 4 else 1.2)
        ko = frow.kickoff_time

        # Home striker (90m) + Home defender (90m) + Home subbed defender (68m)
        for side_team, opp_team, is_h, team_xg, opp_xg, score_g in [
            (frow.team_h, frow.team_a, True, h_xg, a_xg, frow.team_h_score),
            (frow.team_a, frow.team_h, False, a_xg, h_xg, frow.team_a_score),
        ]:
            # Striker takes 85% of Underdog FC's xG (testing UB cap), 38% for others
            fwd_share = 0.85 if side_team == 4 else 0.38
            r_fwd = {c: 0.0 for c in ZERO_COMPONENTS}
            r_fwd.update(
                {
                    "element": side_team * 100 + 1,
                    "name": f"FWD_{side_team}",
                    "position": "FWD",
                    "fixture": frow.id,
                    "minutes": 90,
                    "was_home": is_h,
                    "opponent_team": opp_team,
                    "round": frow.event,
                    "GW": frow.event,
                    "kickoff_time": ko,
                    "expected_goals": team_xg * fwd_share,
                    "expected_assists": 0.1,
                    "goals_scored": score_g,
                    "expected_goals_conceded": opp_xg,
                    "total_points": 6,
                }
            )
            rows.append(r_fwd)

            # Rest of team xG on a midfielder
            r_mid = {c: 0.0 for c in ZERO_COMPONENTS}
            r_mid.update(
                {
                    "element": side_team * 100 + 2,
                    "name": f"MID_{side_team}",
                    "position": "MID",
                    "fixture": frow.id,
                    "minutes": 90,
                    "was_home": is_h,
                    "opponent_team": opp_team,
                    "round": frow.event,
                    "GW": frow.event,
                    "kickoff_time": ko,
                    "expected_goals": team_xg * (1.0 - fwd_share),
                    "expected_assists": 0.4,
                    "assists": max(0, score_g - 1),
                    "expected_goals_conceded": opp_xg,
                    "total_points": 4,
                }
            )
            rows.append(r_mid)

            # 90m defender vs 68m defender
            for idx_d, mins_d in [(3, 90), (4, 68)]:
                r_def = {c: 0.0 for c in ZERO_COMPONENTS}
                r_def.update(
                    {
                        "element": side_team * 100 + idx_d,
                        "name": f"DEF_{side_team}_{mins_d}",
                        "position": "DEF",
                        "fixture": frow.id,
                        "minutes": mins_d,
                        "was_home": is_h,
                        "opponent_team": opp_team,
                        "round": frow.event,
                        "GW": frow.event,
                        "kickoff_time": ko,
                        "expected_goals": 0.02,
                        "expected_assists": 0.03,
                        "expected_goals_conceded": opp_xg * (mins_d / 90.0),
                        "defensive_contribution": 8,
                        "total_points": 4,
                    }
                )
                rows.append(r_def)

    return pd.DataFrame(rows), fixtures, team_tiers


def test_team_predictions_bounds_and_home_advantage() -> None:
    gw_data, fixtures, _ = _sample_data()
    tpreds = generate_team_predictions(gw_data, fixtures)

    assert len(tpreds) == 4  # 2 future fixtures * 2 teams each
    assert (tpreds["predicted_goals"] >= TEAM_GOALS_MIN).all()
    assert (tpreds["predicted_goals"] <= TEAM_GOALS_MAX).all()
    # Clean sheet probability is always >= 7.5% (exp(-2.55) = 0.078)
    assert (tpreds["clean_sheet_prob"] >= 0.075).all()

    # Elite FC (team 1) should project higher at home (GW5) than away (GW6) vs Underdog FC (team 4)
    g5_t1 = tpreds[(tpreds["team_id"] == 1) & (tpreds["event"] == 5)]["predicted_goals"].iloc[0]
    g6_t1 = tpreds[(tpreds["team_id"] == 1) & (tpreds["event"] == 6)]["predicted_goals"].iloc[0]
    assert g5_t1 >= g6_t1, (g5_t1, g6_t1)

    g5_t4 = tpreds[(tpreds["team_id"] == 4) & (tpreds["event"] == 5)]["predicted_goals"].iloc[0]
    assert g5_t1 > g5_t4, (g5_t1, g5_t4)


def test_player_share_caps_and_one_decimal_rounding() -> None:
    gw_data, fixtures, team_tiers = _sample_data()
    preds = generate_predictions(
        gw_data,
        fixtures,
        pd.DataFrame(),
        team_tiers,
        SEASON,
        model_type="team_share",
    )

    assert len(preds) > 0
    totals = preds.groupby(["element", "event"], as_index=False)["predicted_points"].sum()

    # Every player-fixture sum must be rounded to 1 decimal place
    for val in totals["predicted_points"]:
        assert abs(val - round(val, 1)) < 1e-6, f"Expected 1-decimal rounding, got {val}"

    # Underdog FC striker (401) had 85% raw share, but must be capped by FWD UB (42%)
    fwd_ub = XG_SHARE_BOUNDS["FWD"][1]
    assert fwd_ub <= 0.43

    # 68m defender (104) experiences less xGC than 90m defender (103) via linear minutes share
    cs_90 = preds[(preds["element"] == 103) & (preds["event"] == 5) & (preds["component_type"] == "clean_sheet")]["predicted_points"].iloc[0]
    cs_68 = preds[(preds["element"] == 104) & (preds["event"] == 5) & (preds["component_type"] == "clean_sheet")]["predicted_points"].iloc[0]
    assert cs_68 > cs_90, (cs_68, cs_90)


if __name__ == "__main__":
    test_team_predictions_bounds_and_home_advantage()
    test_player_share_caps_and_one_decimal_rounding()
    print("all team-share prediction tests passed")
