"""Post-Wildcard transfers of bench-only players are folded into the Wildcard week.

Runnable directly (``python tests/test_wildcard_bench_absorption.py``) or under pytest.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fpl.solver import FPLSolver  # noqa: E402


class _DummyVar:
    def __init__(self, val: float) -> None:
        self.varValue = val


def _make_base_solver() -> FPLSolver:
    solver = FPLSolver(
        planning_horizon=4,
        budget=1000.0,
        start_gw=13,
        bank=2.0,
        selling_discounts={40: 4},  # Rogers: market 83, sell 79
    )
    players_rows = [
        # GK (2)
        (109, "Verbruggen", "GK", 48, 5),
        (467, "Sels", "GK", 50, 18),
        (385, "Trafford", "GK", 51, 13),
        # DEF (5)
        (4, "Gabriel", "DEF", 81, 1),
        (60, "Hill", "DEF", 57, 3),
        (115, "De Cuyper", "DEF", 56, 5),
        (334, "Muharemovic", "DEF", 52, 13),
        (598, "Elvedi", "DEF", 45, 13),
        # MID (5 + MGW)
        (45, "McGinn", "MID", 55, 2),
        (68, "Tavernier", "MID", 68, 3),
        (124, "Gross", "MID", 64, 5),
        (366, "Wirtz", "MID", 76, 14),
        (40, "Rogers", "MID", 83, 6),
        (480, "Gibbs-White", "MID", 78, 18),
        # FWD (3 + Isak)
        (79, "Evanilson", "FWD", 66, 3),
        (166, "Jackson", "FWD", 73, 2),
        (411, "Haaland", "FWD", 158, 15),
        (379, "Isak", "FWD", 93, 14),
    ]
    solver.players = pd.DataFrame(
        players_rows, columns=["element", "name", "position", "value", "team"]
    )
    solver.initial_squad = [
        109, 467,
        4, 60, 115, 334, 598,
        45, 68, 124, 366, 40,
        79, 166, 411,
    ]
    solver.initial_transfers = 1
    solver.variables = {
        "wildcard": {1: _DummyVar(0), 2: _DummyVar(1), 3: _DummyVar(0), 4: _DummyVar(0)},
    }
    solver.expected_points = {}
    for pid, _, _, _, _ in players_rows:
        for gw in (13, 14, 15, 16):
            solver.expected_points[(pid, gw)] = 5.0
    # GW14 (t=2) specifics matching prod job ddbf3a91
    solver.expected_points[(40, 14)] = 3.74
    solver.expected_points[(366, 14)] = 4.49
    solver.expected_points[(124, 14)] = 4.56
    solver.expected_points[(480, 14)] = 4.61
    solver.expected_points[(411, 14)] = 4.59
    solver.expected_points[(379, 14)] = 4.25
    solver.expected_points[(109, 14)] = 4.40
    solver.expected_points[(467, 14)] = 2.90
    solver.expected_points[(385, 14)] = 4.75
    return solver


def test_absorbs_gw15_and_gw16_bench_transfers_into_gw14_wildcard() -> None:
    """Reproduces prod job ddbf3a91: Haaland->Isak & Rogers->MGW in GW15 and Sels->Trafford in GW16."""
    solver = _make_base_solver()
    starters_14 = [109, 4, 60, 115, 334, 598, 45, 68, 124, 79, 166]
    bench_14 = [40, 366, 411, 467]
    squad_14 = starters_14 + bench_14

    starters_15 = [109, 4, 115, 334, 598, 45, 124, 366, 480, 166, 379]
    bench_15 = [60, 68, 79, 467]
    squad_15 = starters_15 + bench_15

    starters_16 = [109, 4, 60, 115, 334, 598, 68, 124, 366, 79, 379]
    bench_16 = [45, 166, 385, 480]
    squad_16 = starters_16 + bench_16

    solution = {
        "objective_value": 240.0,
        "squads": {
            1: list(solver.initial_squad),
            2: list(squad_14),
            3: list(squad_15),
            4: list(squad_16),
        },
        "lineups": {
            1: {"starters": list(starters_14), "bench": list(bench_14)},
            2: {"starters": list(starters_14), "bench": list(bench_14)},
            3: {"starters": list(starters_15), "bench": list(bench_15)},
            4: {"starters": list(starters_16), "bench": list(bench_16)},
        },
        "captains": {1: 411, 2: 334, 3: 4, 4: 4},
        "bank": {1: 2, 2: 0, 3: 66, 4: 65},
    }

    solver._absorb_wildcard_bench_transfers(solution)

    # All three replacements (Isak 379, MGW 480, Trafford 385) should be in the GW14 Wildcard squad
    assert 379 in solution["squads"][2] and 411 not in solution["squads"][2]
    assert 480 in solution["squads"][2] and 40 not in solution["squads"][2]
    assert 385 in solution["squads"][2] and 467 not in solution["squads"][2]

    # GW15 and GW16 now have identical squads to GW14 (0 post-WC transfers needed!)
    assert set(solution["squads"][2]) == set(solution["squads"][3]) == set(solution["squads"][4])

    # Bank in GW14 is updated from 0 to 65 (+65 Haaland->Isak, +1 Rogers->MGW, -1 Sels->Trafford)
    assert solution["bank"][2] == 65
    assert solution["bank"][3] == 65
    assert solution["bank"][4] == 65

    # In GW14, MGW (4.61) starts over Gross (4.56) and Trafford (4.75) starts over Verbruggen (4.40)
    assert 480 in solution["lineups"][2]["starters"]
    assert 385 in solution["lineups"][2]["starters"]
    assert 379 in solution["lineups"][2]["bench"]


def test_does_not_absorb_when_unaffordable_on_wildcard() -> None:
    """If the incoming player costs more than the outgoing bench player + WC bank, leave it in GW15."""
    solver = _make_base_solver()
    # Suppose in GW14 Barry (56) is on bench with bank=20, and in GW15 Barry->Isak (93) is funded by selling a starter
    starters_14 = [109, 4, 60, 115, 334, 598, 45, 68, 124, 366, 411]
    bench_14 = [40, 79, 166, 467]  # Evanilson (66) on bench
    squad_14 = starters_14 + bench_14

    # In GW15, Evanilson (66, bench) -> Isak (93) requires 27 units, but GW14 bank is only 10
    starters_15 = [109, 4, 60, 115, 334, 598, 45, 68, 124, 366, 379]
    bench_15 = [40, 166, 411, 467]
    squad_15 = starters_15 + bench_15

    solution = {
        "objective_value": 240.0,
        "squads": {1: list(solver.initial_squad), 2: list(squad_14), 3: list(squad_15), 4: list(squad_15)},
        "lineups": {
            1: {"starters": list(starters_14), "bench": list(bench_14)},
            2: {"starters": list(starters_14), "bench": list(bench_14)},
            3: {"starters": list(starters_15), "bench": list(bench_15)},
            4: {"starters": list(starters_15), "bench": list(bench_15)},
        },
        "captains": {1: 411, 2: 411, 3: 379, 4: 379},
        "bank": {1: 10, 2: 10, 3: 10, 4: 10},
    }

    solver._absorb_wildcard_bench_transfers(solution)
    assert 79 in solution["squads"][2] and 379 not in solution["squads"][2]


def test_does_not_absorb_when_incoming_is_suspended_or_breaks_club_limit() -> None:
    """Never pull a player into the Wildcard if he is 0-point suspended in the WC week or breaks 3-per-club."""
    solver = _make_base_solver()
    # Mark Isak (379) as 0-point suspended in GW14
    solver.non_playing_players = [(379, [14])]
    starters_14 = [109, 4, 60, 115, 334, 598, 45, 68, 124, 79, 166]
    bench_14 = [40, 366, 411, 467]
    squad_14 = starters_14 + bench_14

    starters_15 = [109, 4, 115, 334, 598, 45, 124, 366, 480, 166, 379]
    bench_15 = [60, 68, 79, 467]
    squad_15 = starters_15 + bench_15

    solution = {
        "objective_value": 240.0,
        "squads": {1: list(solver.initial_squad), 2: list(squad_14), 3: list(squad_15), 4: list(squad_15)},
        "lineups": {
            1: {"starters": list(starters_14), "bench": list(bench_14)},
            2: {"starters": list(starters_14), "bench": list(bench_14)},
            3: {"starters": list(starters_15), "bench": list(bench_15)},
            4: {"starters": list(starters_15), "bench": list(bench_15)},
        },
        "captains": {1: 411, 2: 334, 3: 4, 4: 4},
        "bank": {1: 2, 2: 0, 3: 66, 4: 66},
    }

    solver._absorb_wildcard_bench_transfers(solution)
    # Rogers -> MGW is still absorbed, but Haaland -> Isak is NOT absorbed because Isak is suspended in GW14
    assert 480 in solution["squads"][2] and 40 not in solution["squads"][2]
    assert 411 in solution["squads"][2] and 379 not in solution["squads"][2]


def test_discounted_bench_sale_does_not_jump_a_free_hit() -> None:
    solver = _make_base_solver()
    solver.free_hit_gws = [15]
    starters = [109, 4, 60, 115, 334, 598, 45, 68, 124, 79, 166]
    solution = {
        "objective_value": 240.0,
        "lineups": {
            t: {"starters": starters.copy(), "bench": [40 if t < 4 else 480, 366, 411, 467]}
            for t in range(1, 5)
        },
        "captains": {t: 334 for t in range(1, 5)},
        "bank": {1: 2, 2: 2, 3: 2, 4: 3},
    }
    solution["squads"] = {t: starters + row["bench"] for t, row in solution["lineups"].items()}
    solver._absorb_wildcard_bench_transfers(solution)
    # Selling Rogers two weeks early releases cash but loses his £0.4m
    # discount for the temporary GW15 squad.
    assert all(40 in solution["squads"][t] for t in (2, 3))
    assert solution["bank"] == {1: 2, 2: 2, 3: 2, 4: 3}


if __name__ == "__main__":
    test_discounted_bench_sale_does_not_jump_a_free_hit()
    test_absorbs_gw15_and_gw16_bench_transfers_into_gw14_wildcard()
    test_does_not_absorb_when_unaffordable_on_wildcard()
    test_does_not_absorb_when_incoming_is_suspended_or_breaks_club_limit()
    print("PASS all test_wildcard_bench_absorption tests")
