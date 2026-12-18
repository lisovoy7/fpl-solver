"""Early-wildcard penalty must taper down as the chip approaches expiry (GW19 / GW38).

Regression tests for the late-half Wildcard distortion where GW17 carried a fixed -9.5 pt
penalty (and GW18 carried -15.0 at GW18!) right before the GW19 expiry deadline, causing
unforced plans to reject a clearly superior GW17 Wildcard (+4.9 xP) in favour of GW19.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fpl.solver import FPLSolver  # noqa: E402


def _make_solver(start_gw: int, horizon: int = 6, wildcard_rate: float = 2.5, force_wildcard_gw=None) -> FPLSolver:
    return FPLSolver(
        planning_horizon=horizon,
        budget=1000,
        start_gw=start_gw,
        solver_name="HIGHS",
        wildcard_rate=wildcard_rate,
        force_wildcard_gw=force_wildcard_gw,
    )


def test_far_from_expiry_keeps_original_schedule():
    solver = _make_solver(start_gw=4, horizon=6)
    got = [solver._wildcard_early_penalty(t) for t in range(1, 7)]
    assert got == [15.0, 9.5, 5.5, 2.5, 1.0, 0.0]

    solver_h2 = _make_solver(start_gw=22, horizon=6)
    got_h2 = [solver_h2._wildcard_early_penalty(t) for t in range(1, 7)]
    assert got_h2 == [15.0, 9.5, 5.5, 2.5, 1.0, 0.0]


def test_near_first_half_expiry_tapers_smoothly_and_is_time_consistent():
    # At GW16 (3 weeks left before GW19): GW16=5.5, GW17=2.5, GW18=1.0, GW19=0.0
    s16 = _make_solver(start_gw=16, horizon=5)
    assert [s16._wildcard_early_penalty(t) for t in range(1, 5)] == [5.5, 2.5, 1.0, 0.0]

    # At GW17 (2 weeks left before GW19): GW17 stays 2.5, GW18 stays 1.0, GW19=0.0
    s17 = _make_solver(start_gw=17, horizon=4)
    assert [s17._wildcard_early_penalty(t) for t in range(1, 4)] == [2.5, 1.0, 0.0]

    # At GW18 (1 week left before GW19): GW18 stays 1.0 (NOT 15.0!), GW19=0.0
    s18 = _make_solver(start_gw=18, horizon=3)
    assert [s18._wildcard_early_penalty(t) for t in range(1, 3)] == [1.0, 0.0]

    # At GW15 (4 weeks left before GW19): GW15=9.5, GW16=5.5, GW17=2.5, GW18=1.0, GW19=0.0
    s15 = _make_solver(start_gw=15, horizon=5)
    assert [s15._wildcard_early_penalty(t) for t in range(1, 6)] == [9.5, 5.5, 2.5, 1.0, 0.0]


def test_near_second_half_expiry_tapers_smoothly():
    s35 = _make_solver(start_gw=35, horizon=4)
    assert [s35._wildcard_early_penalty(t) for t in range(1, 5)] == [5.5, 2.5, 1.0, 0.0]

    s37 = _make_solver(start_gw=37, horizon=2)
    assert [s37._wildcard_early_penalty(t) for t in range(1, 3)] == [1.0, 0.0]


def test_disabled_when_rate_zero_or_gw_forced():
    s_off = _make_solver(start_gw=16, horizon=4, wildcard_rate=0.0)
    assert [s_off._wildcard_early_penalty(t) for t in range(1, 5)] == [0.0, 0.0, 0.0, 0.0]

    s_forced = _make_solver(start_gw=16, horizon=4, wildcard_rate=2.5, force_wildcard_gw=17)
    assert [s_forced._wildcard_early_penalty(t) for t in range(1, 5)] == [5.5, 0.0, 1.0, 0.0]


def _solve_gw16_wc_timing(gw17_rebuild_bonus: float, force_wc_gw=None) -> dict:
    """Minimal 4-GW (GW16-GW19) solve where rebuilding the 5 MIDs via Wildcard in GW17
    adds `gw17_rebuild_bonus` total xP over waiting until GW19 (spread across GW17-GW18).
    """
    start_gw, horizon = 16, 4
    gks = [1, 2]
    defs = [3, 4, 5, 6, 7]
    mids_init = [8, 9, 10, 11, 12]
    mids_new = [21, 22, 23, 24, 25]
    fwds = [13, 14, 15]
    squad = gks + defs + mids_init + fwds
    all_ids = squad + mids_new

    pos_map = (
        {p: "GK" for p in gks}
        | {p: "DEF" for p in defs}
        | {p: "MID" for p in mids_init + mids_new}
        | {p: "FWD" for p in fwds}
    )

    gw_rows = []
    pred_rows = []
    # Split `gw17_rebuild_bonus` across 5 new MIDs in GW17 only (so GW17 WC gets all 5
    # immediately, while waiting to GW19 misses GW17's bonus on 4 of the 5 after 1 FT).
    # Keep GW16 identical so GW16 WC has no extra upside over GW17 WC.
    per_mid_gw17_gain = gw17_rebuild_bonus / 4.0  # 4 extra MIDs only reachable via WC in GW17
    for idx, pid in enumerate(all_ids):
        club = (idx % 15) + 1
        gw_rows.append({
            "element": pid,
            "name": f"P{pid}",
            "position": pos_map[pid],
            "team": club,
            "value": 50,
            "GW": 15,
        })
        for gw in range(start_gw, start_gw + horizon):
            if pid in mids_new:
                xp = 2.0 if gw == 16 else (4.0 + per_mid_gw17_gain if gw == 17 else 4.0)
            elif pid in mids_init:
                xp = 4.0
            else:
                xp = 5.0 if pid not in (2, 7, 15) else 2.0
            pred_rows.append({
                "element": pid,
                "name": f"P{pid}",
                "position": pos_map[pid],
                "player_team_id": club,
                "event": gw,
                "GW": gw,
                "predicted_points": xp,
            })

    gw_df = pd.DataFrame(gw_rows)
    pred_df = pd.DataFrame(pred_rows)

    solver = FPLSolver(
        planning_horizon=horizon,
        budget=750,
        start_gw=start_gw,
        solver_name="HIGHS",
        wildcard_rate=2.5,
        force_wildcard_gw=force_wc_gw,
        bank=0,
        first_gw_transfer_penalty=0.0,
    )
    solver.load_player_data(gw_df, pred_df)
    solver.load_predictions(pred_df)
    solver.set_initial_squad(squad, available_transfers=1)
    solver.set_chip_state(wildcard_first_half=0, wildcard_second_half=1)
    solver.build_model()
    assert solver.solve(time_limit=15)
    return solver.extract_solution()


def _wc_gws(sol: dict) -> list[int]:
    start_gw = sol["start_gw"]
    return [
        start_gw + t - 1
        for t, chips in sol["chips"].items()
        if "wildcard" in chips
    ]


def test_gw16_solve_picks_gw17_wildcard_for_meaningful_gain_and_matches_forced_objective():
    # +5.0 xP gain in GW17 easily clears the 2.5 pt expiry-tapered penalty (used to fail -9.5!)
    free_sol = _solve_gw16_wc_timing(gw17_rebuild_bonus=5.0, force_wc_gw=None)
    forced_sol = _solve_gw16_wc_timing(gw17_rebuild_bonus=5.0, force_wc_gw=17)

    assert _wc_gws(free_sol) == [17]
    assert free_sol["objective_value"] == forced_sol["objective_value"]


def test_gw16_solve_still_waits_for_gw19_when_gw17_gain_is_tiny():
    # +1.2 xP gain in GW17 is below the 2.5 pt bar, so the solver still holds WC to GW19
    free_sol = _solve_gw16_wc_timing(gw17_rebuild_bonus=1.2, force_wc_gw=None)
    assert _wc_gws(free_sol) == [19]
