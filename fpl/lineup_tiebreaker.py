"""
Post-solve bench-vs-lineup template tie-breaker.

When two players in a gameweek's 15-man squad are separated by a tiny expected-points
gap (within ~0.3 xP), pure xP can bench a high-ownership template starter in favour of
a cheap differential. This module re-selects the starting XI from the already-chosen
15-man squad by maximising `xP + template_bonus` subject to all FPL formation and
user-override constraints, while keeping transfers, chips, and displayed xP untouched.
"""

from __future__ import annotations

import itertools
import logging
from typing import (
    TYPE_CHECKING,
    AbstractSet,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

if TYPE_CHECKING:
    from fpl.solver import FPLSolver

logger = logging.getLogger(__name__)

DEFAULT_LINEUP_TEMPLATE_BONUS = 0.30
TEMPLATE_TSB_WEIGHT = 0.75
TEMPLATE_PRICE_WEIGHT = 0.25
TEMPLATE_TSB_CAP_PCT = 50.0
TEMPLATE_PRICE_MIN_M = 4.0
TEMPLATE_PRICE_MAX_M = 12.0

LINEUP_CONSTRAINTS: Dict[str, Tuple[int, int]] = {
    "GK": (1, 1),
    "DEF": (3, 5),
    "MID": (2, 5),
    "FWD": (1, 3),
}
TOTAL_LINEUP_SIZE = 11


def compute_template_bonus(
    selected_by_percent: float,
    price_m: float,
    max_bonus: float = DEFAULT_LINEUP_TEMPLATE_BONUS,
) -> float:
    """Compute a player's invisible bench-vs-lineup template bonus in `[0, max_bonus]`.

    Combines ownership percentage (75%, saturating at 50% TSB) and price (25%, scaled
    linearly from £4.0m to £12.0m).
    """
    if max_bonus <= 0.0:
        return 0.0
    tsb_norm = min(max(float(selected_by_percent), 0.0) / TEMPLATE_TSB_CAP_PCT, 1.0)
    price_span = TEMPLATE_PRICE_MAX_M - TEMPLATE_PRICE_MIN_M
    price_norm = min(
        max((float(price_m) - TEMPLATE_PRICE_MIN_M) / price_span, 0.0),
        1.0,
    )
    return float(max_bonus) * (
        TEMPLATE_TSB_WEIGHT * tsb_norm + TEMPLATE_PRICE_WEIGHT * price_norm
    )


def build_template_bonus_map(
    bootstrap: Optional[Mapping[str, Any]],
    max_bonus: float = DEFAULT_LINEUP_TEMPLATE_BONUS,
) -> Dict[int, float]:
    """Build `{element_id: bonus}` from FPL bootstrap `elements`."""
    if not bootstrap or max_bonus <= 0.0:
        return {}

    elements = bootstrap.get("elements") or []
    bonuses: Dict[int, float] = {}
    for el in elements:
        raw_id = el.get("id")
        if raw_id is None:
            continue
        try:
            pid = int(raw_id)
        except (TypeError, ValueError):
            logger.warning("Skipping bootstrap element with invalid id=%r", raw_id)
            continue

        try:
            tsb = float(el.get("selected_by_percent") or 0.0)
        except (TypeError, ValueError):
            logger.warning(
                "Invalid selected_by_percent=%r for player %d — defaulting to 0.0",
                el.get("selected_by_percent"),
                pid,
            )
            tsb = 0.0

        try:
            price_m = float(el.get("now_cost") or 0.0) / 10.0
        except (TypeError, ValueError):
            logger.warning(
                "Invalid now_cost=%r for player %d — defaulting to 0.0",
                el.get("now_cost"),
                pid,
            )
            price_m = 0.0

        bonuses[pid] = compute_template_bonus(tsb, price_m, max_bonus=max_bonus)

    return bonuses


def _effective_formation_bounds(
    forced_formation: Optional[Mapping[str, int]] = None,
) -> Dict[str, Tuple[int, int]]:
    """Return `(min, max)` starter counts per position, respecting any forced formation."""
    if not forced_formation:
        return dict(LINEUP_CONSTRAINTS)
    return {
        pos: (
            (int(forced_formation[pos]), int(forced_formation[pos]))
            if pos in forced_formation
            else bounds
        )
        for pos, bounds in LINEUP_CONSTRAINTS.items()
    }


def _is_valid_formation(
    xi: Sequence[int],
    positions: Mapping[int, str],
    bounds: Mapping[str, Tuple[int, int]],
) -> bool:
    counts = {"GK": 0, "DEF": 0, "MID": 0, "FWD": 0}
    for pid in xi:
        pos = positions.get(pid)
        if pos not in counts:
            return False
        counts[pos] += 1
    for pos, (lo, hi) in bounds.items():
        if counts[pos] < lo or counts[pos] > hi:
            return False
    return True


def choose_template_lineup(
    squad: Sequence[int],
    current_starters: Sequence[int],
    positions: Mapping[int, str],
    xp_by_player: Mapping[int, float],
    template_bonus: Mapping[int, float],
    captain: Optional[int],
    vice_captain: Optional[int],
    forced_starters: AbstractSet[int] = frozenset(),
    forced_bench: AbstractSet[int] = frozenset(),
    forced_vice_captain: Optional[int] = None,
    non_playing: AbstractSet[int] = frozenset(),
    fodder_only: AbstractSet[int] = frozenset(),
    forced_formation: Optional[Mapping[str, int]] = None,
    hit_xp_threshold: Optional[float] = 2.0,
    max_bonus: float = DEFAULT_LINEUP_TEMPLATE_BONUS,
) -> Tuple[List[int], List[int], Optional[int], bool]:
    """Pick the best valid starting XI from a 15-man squad using `xP + template_bonus`.

    Exact enumeration over the ~500 valid formations in a 15-man squad (<0.2ms).
    Never overrides forced starters/bench/captain/vice-captain, never breaks formation
    rules, and never promotes a non-playing, 0-xP, bench-fodder, or `<= hit_xp_threshold`
    bench player into the starting XI.

    Returns:
        `(starters, bench, vice_captain, changed)`
    """
    squad_list = [int(p) for p in squad]
    squad_set = set(squad_list)
    orig_starters = [int(p) for p in current_starters if int(p) in squad_set]
    orig_starter_set = set(orig_starters)
    orig_bench = [p for p in squad_list if p not in orig_starter_set]

    if (
        max_bonus <= 0.0
        or not template_bonus
        or len(squad_list) <= TOTAL_LINEUP_SIZE
        or len(orig_starters) != TOTAL_LINEUP_SIZE
    ):
        return orig_starters, orig_bench, vice_captain, False

    locked_in: Set[int] = {int(p) for p in forced_starters if int(p) in squad_set}
    if captain is not None and int(captain) in squad_set:
        locked_in.add(int(captain))
    if forced_vice_captain is not None and int(forced_vice_captain) in squad_set:
        locked_in.add(int(forced_vice_captain))

    locked_out: Set[int] = set()
    for p in squad_list:
        if p in locked_in:
            continue
        if p in forced_bench or p in fodder_only:
            locked_out.add(p)
            continue
        if p not in orig_starter_set:
            xp = float(xp_by_player.get(p, 0.0))
            if (
                p in non_playing
                or xp <= 0.0
                or (hit_xp_threshold is not None and xp <= float(hit_xp_threshold))
            ):
                locked_out.add(p)

    flexible = [p for p in squad_list if p not in locked_in and p not in locked_out]
    slots_needed = TOTAL_LINEUP_SIZE - len(locked_in)
    if slots_needed < 0 or slots_needed > len(flexible):
        return orig_starters, orig_bench, vice_captain, False

    bounds = _effective_formation_bounds(forced_formation)
    locked_list = [p for p in squad_list if p in locked_in]

    best_score: Optional[Tuple[float, float, int]] = None
    best_xi: Optional[Tuple[int, ...]] = None

    for combo in itertools.combinations(flexible, slots_needed):
        xi = (*locked_list, *combo)
        if not _is_valid_formation(xi, positions, bounds):
            continue
        raw_xp = sum(float(xp_by_player.get(p, 0.0)) for p in xi)
        adj_xp = raw_xp + sum(float(template_bonus.get(p, 0.0)) for p in xi)
        kept = sum(1 for p in xi if p in orig_starter_set)
        score = (round(adj_xp, 9), round(raw_xp, 9), kept)
        if best_score is None or score > best_score:
            best_score = score
            best_xi = xi

    if best_xi is None:
        return orig_starters, orig_bench, vice_captain, False

    best_xi_set = set(best_xi)
    if best_xi_set == orig_starter_set:
        return orig_starters, orig_bench, vice_captain, False

    new_starters = [p for p in squad_list if p in best_xi_set]
    new_bench = [p for p in squad_list if p not in best_xi_set]

    if (
        forced_vice_captain is not None
        and int(forced_vice_captain) in best_xi_set
        and int(forced_vice_captain) != captain
    ):
        new_vc: Optional[int] = int(forced_vice_captain)
    elif vice_captain is not None and int(vice_captain) in best_xi_set and int(vice_captain) != captain:
        new_vc = int(vice_captain)
    else:
        other_starters = [p for p in new_starters if p != captain]
        new_vc = (
            max(
                other_starters,
                key=lambda p: (
                    float(xp_by_player.get(p, 0.0)),
                    float(template_bonus.get(p, 0.0)),
                ),
            )
            if other_starters
            else None
        )

    return new_starters, new_bench, new_vc, True


def _gw_ids_from_tuples(
    entries: Optional[Sequence[Tuple[int, Sequence[int]]]],
    actual_gw: int,
) -> Set[int]:
    return {
        int(pid)
        for pid, gws in (entries or [])
        if actual_gw in (gws or [])
    }


def _forced_vc_for_gw(
    entries: Optional[Sequence[Tuple[int, Sequence[int]]]],
    actual_gw: int,
) -> Optional[int]:
    for pid, gws in (entries or []):
        if actual_gw in (gws or []):
            return int(pid)
    return None


def apply_template_tiebreaker_to_solution(
    solution: Dict[str, Any],
    solver: "FPLSolver",
    template_bonus: Mapping[int, float],
    max_bonus: float = DEFAULT_LINEUP_TEMPLATE_BONUS,
) -> float:
    """Apply the bench-vs-lineup template tie-breaker across all non-FH gameweeks.

    Mutates `solution["lineups"]`, `solution["vice_captains"]`, and
    `solution["objective_value"]` in place so reported expected points stay 100% honest.

    Returns:
        Net change in true expected points across the horizon (to apply to `total_points`).
    """
    if max_bonus <= 0.0 or not template_bonus or solver.players is None:
        return 0.0
    if "position" not in solver.players.columns:
        return 0.0

    positions: Dict[int, str] = {
        int(pid): str(pos)
        for pid, pos in zip(solver.players["element"], solver.players["position"])
    }

    expected_points: Dict[Tuple[int, int], float] = {}
    if solver.predictions is not None and not solver.predictions.empty:
        for _, row in solver.predictions.iterrows():
            key = (int(row["element"]), int(row["event"]))
            expected_points[key] = expected_points.get(key, 0.0) + float(row["predicted_points"])
    elif getattr(solver, "expected_points", None):
        expected_points = {
            (int(p), int(gw)): float(v)
            for (p, gw), v in solver.expected_points.items()
        }

    lineup_weight = 1.0 - float(getattr(solver, "sub_probability", 0.0))
    bench_weight = (11.0 * float(getattr(solver, "sub_probability", 0.0))) / 4.0
    starter_vs_bench_mult = lineup_weight - bench_weight

    total_delta = 0.0
    fh_gws = set(getattr(solver, "free_hit_gws", []) or [])
    fodder_only = set(getattr(solver, "fodder_only_players", set()) or set())
    hit_xp_threshold = getattr(solver, "hit_xp_threshold", 2.0)

    solution["lineups"] = dict(solution.get("lineups") or {})
    solution["vice_captains"] = dict(solution.get("vice_captains") or {})

    for t in range(1, solver.T + 1):
        actual_gw = solver.start_gw + t - 1
        chips = (solution.get("chips") or {}).get(t) or []
        if actual_gw in fh_gws or "free_hit" in chips:
            continue

        lineup_data = (solution.get("lineups") or {}).get(t)
        if not lineup_data:
            continue

        orig_starters = [int(p) for p in lineup_data.get("starters", [])]
        orig_bench = [int(p) for p in lineup_data.get("bench", [])]
        squad = [int(p) for p in (solution.get("squads") or {}).get(t, orig_starters + orig_bench)]
        if not squad or len(orig_starters) != TOTAL_LINEUP_SIZE:
            continue

        xp_gw = {p: expected_points.get((p, actual_gw), 0.0) for p in squad}
        captain = (solution.get("captains") or {}).get(t)
        vice_captain = (solution.get("vice_captains") or {}).get(t)

        forced_starters = (
            _gw_ids_from_tuples(solver.forced_lineup_players, actual_gw)
            | _gw_ids_from_tuples(getattr(solver, "forced_captain_players", None), actual_gw)
        )
        forced_bench = _gw_ids_from_tuples(getattr(solver, "forced_bench_players", None), actual_gw)
        forced_vc = _forced_vc_for_gw(getattr(solver, "forced_vice_captain_players", None), actual_gw)
        non_playing = _gw_ids_from_tuples(getattr(solver, "non_playing_players", None), actual_gw)
        forced_formation = getattr(solver, "forced_formation", None) if t == 1 else None

        new_starters, new_bench, new_vc, changed = choose_template_lineup(
            squad=squad,
            current_starters=orig_starters,
            positions=positions,
            xp_by_player=xp_gw,
            template_bonus=template_bonus,
            captain=captain,
            vice_captain=vice_captain,
            forced_starters=forced_starters,
            forced_bench=forced_bench,
            forced_vice_captain=forced_vc,
            non_playing=non_playing,
            fodder_only=fodder_only,
            forced_formation=forced_formation,
            hit_xp_threshold=hit_xp_threshold,
            max_bonus=max_bonus,
        )
        if not changed:
            continue

        solution["lineups"][t] = {"starters": new_starters, "bench": new_bench}
        if new_vc is not None:
            solution.setdefault("vice_captains", {})[t] = new_vc

        old_xp = sum(xp_gw.get(p, 0.0) for p in orig_starters)
        new_xp = sum(xp_gw.get(p, 0.0) for p in new_starters)
        is_bb = "bench_boost" in chips or actual_gw == getattr(solver, "bench_boost_gw", -1)
        gw_delta = 0.0 if is_bb else starter_vs_bench_mult * (new_xp - old_xp)
        total_delta += gw_delta

        swapped_in = [p for p in new_starters if p not in set(orig_starters)]
        swapped_out = [p for p in orig_starters if p not in set(new_starters)]
        logger.info(
            "GW%d lineup template tie-breaker: in=%s out=%s (delta=%.2f xP%s)",
            actual_gw,
            [(p, round(xp_gw.get(p, 0.0), 2), round(template_bonus.get(p, 0.0), 2)) for p in swapped_in],
            [(p, round(xp_gw.get(p, 0.0), 2), round(template_bonus.get(p, 0.0), 2)) for p in swapped_out],
            gw_delta,
            ", BB" if is_bb else "",
        )

    if total_delta != 0.0 and "objective_value" in solution:
        solution["objective_value"] = float(solution["objective_value"]) + total_delta

    return total_delta


def apply_template_tiebreaker_to_free_hit(
    fh_result: Mapping[str, Any],
    gw: int,
    start_gw: int,
    template_bonus: Mapping[int, float],
    forced_lineup_players: Optional[Sequence[Tuple[int, Sequence[int]]]] = None,
    forced_bench_players: Optional[Sequence[Tuple[int, Sequence[int]]]] = None,
    forced_captain_players: Optional[Sequence[Tuple[int, Sequence[int]]]] = None,
    forced_vice_captain_players: Optional[Sequence[Tuple[int, Sequence[int]]]] = None,
    non_playing_players: Optional[Sequence[Tuple[int, Sequence[int]]]] = None,
    forced_formation: Optional[Mapping[str, int]] = None,
    hit_xp_threshold: Optional[float] = 2.0,
    max_bonus: float = DEFAULT_LINEUP_TEMPLATE_BONUS,
) -> Tuple[Dict[str, Any], float]:
    """Apply the bench-vs-lineup template tie-breaker to a single Free Hit GW result.

    Returns a new dict (leaving the input untouched) and the net xP delta.
    """
    result_copy = dict(fh_result)
    squad_details = fh_result.get("squad_details")
    if max_bonus <= 0.0 or not template_bonus or not squad_details:
        return result_copy, 0.0

    positions: Dict[int, str] = {}
    xp_gw: Dict[int, float] = {}
    squad: List[int] = []
    orig_starters: List[int] = []
    captain: Optional[int] = fh_result.get("captain")
    vice_captain: Optional[int] = fh_result.get("vice_captain")

    for pos in ("GK", "DEF", "MID", "FWD"):
        for entry in squad_details.get(pos, []):
            pid = int(entry["element"])
            squad.append(pid)
            positions[pid] = pos
            xp_gw[pid] = float(entry.get("points", 0.0))
            if entry.get("is_starter"):
                orig_starters.append(pid)
            if entry.get("is_captain"):
                captain = pid
            if entry.get("is_vice_captain"):
                vice_captain = pid

    forced_starters = (
        _gw_ids_from_tuples(forced_lineup_players, gw)
        | _gw_ids_from_tuples(forced_captain_players, gw)
    )
    forced_bench = _gw_ids_from_tuples(forced_bench_players, gw)
    forced_vc = _forced_vc_for_gw(forced_vice_captain_players, gw)
    non_playing = _gw_ids_from_tuples(non_playing_players, gw)
    eff_formation = forced_formation if gw == start_gw else None

    new_starters, _new_bench, new_vc, changed = choose_template_lineup(
        squad=squad,
        current_starters=orig_starters,
        positions=positions,
        xp_by_player=xp_gw,
        template_bonus=template_bonus,
        captain=captain,
        vice_captain=vice_captain,
        forced_starters=forced_starters,
        forced_bench=forced_bench,
        forced_vice_captain=forced_vc,
        non_playing=non_playing,
        forced_formation=eff_formation,
        hit_xp_threshold=hit_xp_threshold,
        max_bonus=max_bonus,
    )
    if not changed:
        return result_copy, 0.0

    new_starter_set = set(new_starters)
    new_details: Dict[str, List[Dict[str, Any]]] = {}
    for pos, entries in squad_details.items():
        new_details[pos] = [
            {
                **entry,
                "is_starter": int(entry["element"]) in new_starter_set,
                "is_captain": int(entry["element"]) == captain,
                "is_vice_captain": int(entry["element"]) == new_vc,
            }
            for entry in entries
        ]

    old_total = float(fh_result.get("total_points", 0.0))
    cap_pts = xp_gw.get(captain, 0.0) if captain is not None else 0.0
    new_total = float(sum(xp_gw.get(p, 0.0) for p in new_starters) + cap_pts)
    delta = new_total - old_total

    result_copy["lineup"] = new_starters
    result_copy["vice_captain"] = new_vc
    result_copy["total_points"] = new_total
    result_copy["squad_details"] = new_details

    swapped_in = [p for p in new_starters if p not in set(orig_starters)]
    swapped_out = [p for p in orig_starters if p not in new_starter_set]
    logger.info(
        "GW%d Free Hit lineup template tie-breaker: in=%s out=%s (delta=%.2f xP)",
        gw,
        [(p, round(xp_gw.get(p, 0.0), 2), round(template_bonus.get(p, 0.0), 2)) for p in swapped_in],
        [(p, round(xp_gw.get(p, 0.0), 2), round(template_bonus.get(p, 0.0), 2)) for p in swapped_out],
        delta,
    )
    return result_copy, delta
