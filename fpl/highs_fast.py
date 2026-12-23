"""
Fast exact HiGHS solver backend for FPL MILP models.

Eliminates two major MILP bottlenecks without sacrificing optimality:
1. Replaces loose Big-M Bench Boost and Wildcard-banking relaxations with tight
   convex-hull disaggregations (continuous `z_bb` variables and `M=1` banking),
   shrinking the root LP relaxation gap from ~28 points down to ~2 points.
2. Evaluates per-Wildcard-week 160-player LP relaxations in parallel in C++
   (`highspy.Highs.run()` releases the GIL) to obtain an exact global dual bound
   `U_global`, warm-starts the top branches with a millisecond greedy rollout,
   solves compact reduced-cost player kernels in parallel, and verifies global
   optimality directly against `U_global` (falling back to the warm-started full
   model whenever needed).
"""

from __future__ import annotations

import concurrent.futures
import logging
import time
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

import highspy
import pulp

if TYPE_CHECKING:
    from fpl.solver import FPLSolver

logger = logging.getLogger(__name__)

__all__ = [
    "apply_tight_bench_boost_constraints",
    "build_highs_from_pulp",
    "solve_fpl_highs_exact",
    "solve_pulp_milp_highs",
]

CHIP_WINDOWS = {"first_half": (1, 19), "second_half": (20, 38)}
LINEUP_CONSTRAINTS = {"GK": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
TOTAL_LINEUP_SIZE = 11
MAX_PLAYERS_PER_CLUB = 3
MAX_FREE_TRANSFERS = 5
KERNEL_MIN_FULL_SOLVE_PLAYERS = 65
KERNEL_REDUCED_COST_BUFFER = 30


def build_highs_from_pulp(
    lp: pulp.LpProblem,
) -> Tuple[highspy.Highs, List[pulp.LpVariable], Dict[int, int], List[highspy.HighsVarType]]:
    """Build an in-memory `highspy.Highs` LP relaxation from a PuLP `LpProblem`.

    Uses bulk `addCols` and CSR `addRows` calls instead of per-variable/per-row Python
    loops, and tracks column indices in an explicit `id(var) -> col_idx` map so shared
    `LpVariable` instances are never mutated across threads.

    Args:
        lp: Populated PuLP problem.

    Returns:
        Tuple of `(highs_instance, lp_vars, var_to_col, integrality_types)`.
    """
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("parallel", "off")
    inf = highspy.kHighsInf
    obj_mult = -1.0 if lp.sense == pulp.LpMaximize else 1.0

    lp_vars = lp.variables()
    var_to_col: Dict[int, int] = {id(v): i for i, v in enumerate(lp_vars)}
    n_cols = len(lp_vars)
    costs = [0.0] * n_cols
    lbs = [-inf] * n_cols
    ubs = [inf] * n_cols
    integrality: List[highspy.HighsVarType] = []

    obj_dict = lp.objective
    for i, var in enumerate(lp_vars):
        coeff = obj_dict.get(var, 0.0) if obj_dict is not None else 0.0
        if coeff:
            costs[i] = obj_mult * float(coeff)
        if var.lowBound is not None:
            lbs[i] = float(var.lowBound)
        if var.upBound is not None:
            ubs[i] = float(var.upBound)
        if var.cat == pulp.LpInteger:
            integrality.append(highspy.HighsVarType.kInteger)
        else:
            integrality.append(highspy.HighsVarType.kContinuous)

    if n_cols:
        h.addCols(n_cols, costs, lbs, ubs, 0, [], [], [])

    row_lbs: List[float] = []
    row_ubs: List[float] = []
    starts: List[int] = []
    indices: List[int] = []
    values: List[float] = []
    nnz = 0

    for con in lp._constraints.values():
        nz_items = [
            (var_to_col[id(var)], float(coeff))
            for var, coeff in con.items()
            if coeff != 0 and id(var) in var_to_col
        ]
        lb = con.getLb()
        ub = con.getUb()
        if not nz_items:
            # Handle degenerate 0-variable constraint: if 0 violates [lb, ub], add an infeasible row
            if (lb is not None and 0.0 < float(lb) - 1e-9) or (ub is not None and 0.0 > float(ub) + 1e-9):
                if n_cols > 0:
                    starts.append(nnz)
                    row_lbs.append(1.0)
                    row_ubs.append(0.0)
                    indices.append(0)
                    values.append(0.0)
                    nnz += 1
            continue
        starts.append(nnz)
        row_lbs.append(float(lb) if lb is not None else -inf)
        row_ubs.append(float(ub) if ub is not None else inf)
        for col_i, val in nz_items:
            indices.append(col_i)
            values.append(val)
            nnz += 1

    if starts:
        h.addRows(len(starts), row_lbs, row_ubs, nnz, starts, indices, values)

    return h, lp_vars, var_to_col, integrality


def solve_pulp_milp_highs(
    lp: pulp.LpProblem,
    mip_gap: Optional[float] = None,
    time_limit: Optional[float] = None,
    threads: int = 1,
) -> int:
    """Solve a single PuLP MILP directly in memory via `highspy`.

    Args:
        lp: PuLP problem to solve and populate `varValue` on.
        mip_gap: Optional relative optimality gap tolerance.
        time_limit: Optional wall-clock limit in seconds.
        threads: Thread count for HiGHS.

    Returns:
        PuLP status code assigned to `lp.status`.
    """
    h, lp_vars, _var_to_col, integrality = build_highs_from_pulp(lp)
    n_cols = len(lp_vars)
    if n_cols:
        h.changeColsIntegrality(n_cols, list(range(n_cols)), integrality)
    if mip_gap is not None:
        h.setOptionValue("mip_rel_gap", float(mip_gap))
    if time_limit is not None:
        h.setOptionValue("time_limit", float(time_limit))

    h.run()
    status = h.getModelStatus()
    info = h.getInfo()
    has_primal = info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible

    if status == highspy.HighsModelStatus.kOptimal:
        col_values = h.getSolution().col_value
        for i, var in enumerate(lp_vars):
            var.varValue = float(col_values[i])
        lp.assignStatus(pulp.LpStatusOptimal, pulp.LpSolutionOptimal)
    elif has_primal and status in (
        highspy.HighsModelStatus.kTimeLimit,
        highspy.HighsModelStatus.kObjectiveBound,
        highspy.HighsModelStatus.kObjectiveTarget,
        highspy.HighsModelStatus.kIterationLimit,
    ):
        col_values = h.getSolution().col_value
        for i, var in enumerate(lp_vars):
            var.varValue = float(col_values[i])
        lp.assignStatus(pulp.LpStatusOptimal, pulp.LpSolutionIntegerFeasible)
    elif status in (
        highspy.HighsModelStatus.kInfeasible,
        highspy.HighsModelStatus.kUnboundedOrInfeasible,
    ):
        lp.assignStatus(pulp.LpStatusInfeasible, pulp.LpSolutionInfeasible)
    else:
        lp.assignStatus(pulp.LpStatusNotSolved, pulp.LpSolutionNoSolutionFound)

    return lp.status


def apply_tight_bench_boost_constraints(solver: "FPLSolver") -> None:
    """Tighten Bench Boost and Wildcard-banking Big-M constraints in place.

    Replaces the aggregate `bench_boost_points[t] <= M_bb * bench_boost[t]` row
    (where `M_bb` summed the league's top 4 players and allowed ~28 phantom points
    in the LP relaxation) with per-player continuous McCormick variables
    `z_bb[p, t] <= x[p, t] - y[p, t]`, `z_bb[p, t] <= bench_boost[t]`, and
    `sum_p z_bb[p, t] <= 4 * bench_boost[t]`. Also tightens
    `Transfer_Banking_Wildcard_Upper` from `M=15` to the exact `M=1`.

    Preserves the exact same integer feasible set and objective value for all binary
    assignments.

    Args:
        solver: Built `FPLSolver` instance (`solver.build_model()` already called).
    """
    if solver.prob is None or solver.players is None:
        return

    # 1. Tighten Wildcard transfer-banking upper bound from M=15 to exact M=1:
    #    When wildcard[t] == 0: A[t+1] <= A[t] + 1; when wildcard[t] == 1: A[t+1] <= A[t].
    for t in range(1, solver.T):
        cname = f"Transfer_Banking_Wildcard_Upper_{t}"
        if cname in solver.prob.constraints:
            del solver.prob.constraints[cname]
            solver.prob += (
                solver.variables["A"][t + 1]
                <= solver.variables["A"][t] + (1 - solver.variables["wildcard"][t]),
                cname,
            )

    if "bench_boost" not in solver.variables or "bench_boost_points" not in solver.variables:
        return

    players = solver.players["element"].tolist()
    gameweeks = list(range(1, solver.T + 1))
    expected_points = getattr(solver, "expected_points", {}) or {}
    chips_used = getattr(solver, "chips_used", {}) or {}

    bb_used_first = chips_used.get("bench_boost_first_half", 1)
    bb_used_second = chips_used.get("bench_boost_second_half", 1)
    if solver.bench_boost_gw > 0:
        if solver.bench_boost_gw <= CHIP_WINDOWS["first_half"][1]:
            bb_used_first = 0
        else:
            bb_used_second = 0

    lineup_complement = float(solver.sub_probability)
    bench_weight = (11.0 * lineup_complement) / 4.0
    bench_complement = 1.0 - bench_weight

    for t in gameweeks:
        actual_gw = solver.start_gw + t - 1
        for old_name in (f"BenchBoost_Points_Expr_{t}", f"BenchBoost_Points_Active_{t}"):
            if old_name in solver.prob.constraints:
                del solver.prob.constraints[old_name]

        in_first = CHIP_WINDOWS["first_half"][0] <= actual_gw <= CHIP_WINDOWS["first_half"][1]
        in_second = CHIP_WINDOWS["second_half"][0] <= actual_gw <= CHIP_WINDOWS["second_half"][1]
        no_bb_set = set(getattr(solver, "no_bench_boost_gws", None) or [])
        allowed = (in_first and bb_used_first == 0) or (in_second and bb_used_second == 0)
        if actual_gw in solver.free_hit_gws or actual_gw == solver.triple_captain_gw or actual_gw in no_bb_set:
            allowed = False
        if solver.bench_boost_gw > 0 and actual_gw != solver.bench_boost_gw:
            allowed = False

        if not allowed:
            solver.prob += (solver.variables["bench_boost_points"][t] == 0, f"BB_Points_Zero_{t}")
            solver.prob += (solver.variables["bench_boost"][t] == 0, f"BB_Binary_Zero_{t}")
            continue

        z_vars: List[pulp.LpVariable] = []
        bb_bench_terms = []
        starter_comp_terms = []
        pts_list: List[float] = []
        tc_mult = 2.0 if actual_gw == solver.triple_captain_gw else 1.0

        for pid in players:
            if (pid, actual_gw) not in expected_points:
                continue
            ept = solver._effective_xp(pid, actual_gw)
            if ept <= 0.0:
                continue
            pts_list.append(ept)
            if bench_complement > 0.0:
                zv = pulp.LpVariable(f"z_bb_{pid}_{t}", lowBound=0, upBound=1, cat="Continuous")
                z_vars.append(zv)
                solver.prob += (
                    zv <= solver.variables["x"][(pid, t)] - solver.variables["y"][(pid, t)],
                    f"ZBB_Bench_{pid}_{t}",
                )
                solver.prob += (
                    zv <= solver.variables["bench_boost"][t],
                    f"ZBB_Active_{pid}_{t}",
                )
                bb_bench_terms.append(bench_complement * ept * zv)
            if lineup_complement != 0.0:
                starter_comp_terms.append(lineup_complement * ept * solver.variables["y"][(pid, t)])
                starter_comp_terms.append(tc_mult * lineup_complement * ept * solver.variables["c"][(pid, t)])

        if z_vars:
            solver.prob += (
                pulp.lpSum(z_vars) <= 4 * solver.variables["bench_boost"][t],
                f"ZBB_Max4_{t}",
            )

        if lineup_complement != 0.0 and starter_comp_terms:
            pts_list.sort(reverse=True)
            top11_sum = sum(pts_list[:11])
            cap_max = pts_list[0] if pts_list else 0.0
            m_start = max(0.0, lineup_complement * (top11_sum + tc_mult * cap_max))
            z_start = pulp.LpVariable(f"z_bb_start_{t}", lowBound=0, upBound=max(1.0, m_start), cat="Continuous")
            solver.prob += (z_start <= pulp.lpSum(starter_comp_terms), f"ZBB_Start_Expr_{t}")
            solver.prob += (z_start <= m_start * solver.variables["bench_boost"][t], f"ZBB_Start_Act_{t}")
            bb_bench_terms.append(z_start)

        solver.prob += (
            solver.variables["bench_boost_points"][t] <= pulp.lpSum(bb_bench_terms),
            f"ZBB_Total_Pts_{t}",
        )


def _enumerate_wildcard_branches(solver: "FPLSolver") -> List[Tuple[Optional[int], Optional[int]]]:
    """Return all legal `(first_half_wc_t, second_half_wc_t)` internal GW pairs."""
    gameweeks = list(range(1, solver.T + 1))
    if "wildcard" not in solver.variables or not solver.initial_squad:
        return [(None, None)]

    chips_used = getattr(solver, "chips_used", {}) or {}
    fh_internal = {
        gw - solver.start_gw + 1
        for gw in solver.free_hit_gws
        if 1 <= gw - solver.start_gw + 1 <= solver.T
    }
    blocked = (
        fh_internal
        | {
            gw - solver.start_gw + 1
            for gw in (solver.bench_boost_gw, solver.triple_captain_gw)
            if gw and gw > 0
        }
        | {
            gw - solver.start_gw + 1
            for gw in (getattr(solver, "no_wildcard_gws", None) or [])
            if 1 <= gw - solver.start_gw + 1 <= solver.T
        }
    )

    first_half_t = [
        t for t in gameweeks
        if CHIP_WINDOWS["first_half"][0] <= (solver.start_gw + t - 1) <= CHIP_WINDOWS["first_half"][1]
    ]
    second_half_t = [
        t for t in gameweeks
        if CHIP_WINDOWS["second_half"][0] <= (solver.start_gw + t - 1) <= CHIP_WINDOWS["second_half"][1]
    ]

    forced_gw = solver.force_wildcard_gw
    forced_w_int = (forced_gw - solver.start_gw + 1) if forced_gw is not None else None
    forced_in_range = forced_w_int is not None and 1 <= forced_w_int <= solver.T
    forced_in_first = (
        forced_in_range and forced_gw is not None and forced_gw <= CHIP_WINDOWS["first_half"][1]
    )
    forced_in_second = (
        forced_in_range and forced_gw is not None and forced_gw >= CHIP_WINDOWS["second_half"][0]
    )

    if forced_in_first:
        opts_1: List[Optional[int]] = [forced_w_int]
    else:
        rem_1 = max(0, 1 - chips_used.get("wildcard_first_half", 0)) if first_half_t else 0
        unblocked_1 = [t for t in first_half_t if t not in blocked]
        if rem_1 > 0 and unblocked_1:
            must_1 = (
                CHIP_WINDOWS["first_half"][1] in [solver.start_gw + t - 1 for t in first_half_t]
                and len(unblocked_1) >= rem_1
            )
            opts_1 = list(unblocked_1) if must_1 else ([None] + list(unblocked_1))
        else:
            opts_1 = [None]

    if forced_in_second:
        opts_2: List[Optional[int]] = [forced_w_int]
    else:
        rem_2 = max(0, 1 - chips_used.get("wildcard_second_half", 0)) if second_half_t else 0
        unblocked_2 = [t for t in second_half_t if t not in blocked]
        if rem_2 > 0 and unblocked_2:
            must_2 = (
                CHIP_WINDOWS["second_half"][1] in [solver.start_gw + t - 1 for t in second_half_t]
                and len(unblocked_2) >= rem_2
            )
            opts_2 = list(unblocked_2) if must_2 else ([None] + list(unblocked_2))
        else:
            opts_2 = [None]

    return [(w1, w2) for w1 in opts_1 for w2 in opts_2]


def _build_branch_warm_starts(
    solver: "FPLSolver",
    lp_vars: Sequence[pulp.LpVariable],
    var_to_col: Dict[int, int],
    wc_branches: Sequence[Tuple[Optional[int], Optional[int]]],
    allowed_player_set: Set[int],
) -> Dict[Tuple[Optional[int], Optional[int]], Tuple[float, List[float]]]:
    """Construct fast feasible primal warm-start vectors for standard squad rollouts."""
    if (
        not solver.initial_squad
        or solver.players is None
        or solver.forced_lineup_players
        or solver.forced_bench_players
        or solver.forced_squad_players
        or solver.forced_captain_players
        or solver.forced_vice_captain_players
        or solver.banned_players
        or solver.rolled_transfers
        or getattr(solver, "fodder_only_players", None)
        or solver.sub_probability > 0.0
    ):
        return {}

    players = [int(p) for p in solver.players["element"].tolist() if int(p) in allowed_player_set]
    pos_map = dict(zip(solver.players["element"], solver.players["position"]))
    club_map = {p: solver._club_of(p) for p in players}
    if solver._grandfathered_club_excess(club_map):
        return {}

    buy_price = {int(p): float(v) for p, v in zip(solver.players["element"], solver.players["value"])}
    sell_price_init = solver.sale_prices()
    opening_bank = solver.opening_bank()
    horizon_t = solver.T
    gameweeks = list(range(1, horizon_t + 1))
    banned_squad_pairs: Set[Tuple[int, int]] = {
        (int(pid), int(gw) - solver.start_gw + 1)
        for pid, gws in (getattr(solver, "banned_squad_players", None) or [])
        for gw in (gws or [])
    }
    if any(
        (int(p), t) in banned_squad_pairs
        for p in solver.initial_squad
        for t in gameweeks
    ):
        return {}
    fh_internal = {
        gw - solver.start_gw + 1
        for gw in solver.free_hit_gws
        if 1 <= gw - solver.start_gw + 1 <= horizon_t
    }
    no_tr_internal = {gw - solver.start_gw + 1 for gw in (solver.no_transfer_gws or [])}
    no_buy_set: Set[int] = {int(p) for p in (getattr(solver, "no_buy_players", None) or [])}
    expected_points = getattr(solver, "expected_points", {}) or {}

    xp: Dict[Tuple[int, int], float] = {}
    low_pen: Dict[Tuple[int, int], float] = {}
    for t in gameweeks:
        agw = solver.start_gw + t - 1
        for p in players:
            val = 0.0 if t in fh_internal else solver._effective_xp(p, agw)
            xp[(p, t)] = val
            low_pen[(p, t)] = (
                -150.0
                if (t not in fh_internal and solver.hit_xp_threshold is not None and val <= solver.hit_xp_threshold)
                else 0.0
            )

    def pick_lineup_and_cap(squad: List[int], t: int) -> Tuple[Optional[List[int]], Optional[int]]:
        if t in fh_internal:
            return [], None
        agw = solver.start_gw + t - 1
        elig = []
        for p in squad:
            if (p, agw) not in expected_points and solver.club_gameweeks is not None:
                cl = club_map.get(p)
                if cl is not None and agw not in solver.club_gameweeks.get(cl, set()):
                    continue
            elig.append(p)
        limits = solver._gw1_lineup_limits() if t == 1 else LINEUP_CONSTRAINTS
        by_pos = {
            pos: sorted(
                [p for p in elig if pos_map.get(p) == pos],
                key=lambda q: xp[(q, t)] + low_pen[(q, t)],
                reverse=True,
            )
            for pos in ("GK", "DEF", "MID", "FWD")
        }
        for pos, (lo, _hi) in limits.items():
            if len(by_pos[pos]) < lo:
                return None, None
        starters: List[int] = []
        rem_pool: List[int] = []
        for pos, (lo, hi) in limits.items():
            starters.extend(by_pos[pos][:lo])
            rem_pool.extend(by_pos[pos][lo:hi])
        rem_needed = TOTAL_LINEUP_SIZE - len(starters)
        if len(rem_pool) < rem_needed:
            return None, None
        rem_pool.sort(key=lambda q: xp[(q, t)] + low_pen[(q, t)], reverse=True)
        starters.extend(rem_pool[:rem_needed])
        cap = max(starters, key=lambda q: xp[(q, t)])
        return starters, cap

    chips_used = getattr(solver, "chips_used", {}) or {}
    bb_used_1 = (
        0
        if (solver.bench_boost_gw > 0 and solver.bench_boost_gw <= CHIP_WINDOWS["first_half"][1])
        else chips_used.get("bench_boost_first_half", 1)
    )
    bb_used_2 = (
        0
        if (solver.bench_boost_gw > 0 and solver.bench_boost_gw >= CHIP_WINDOWS["second_half"][0])
        else chips_used.get("bench_boost_second_half", 1)
    )
    name_to_idx = {v.name: i for i, v in enumerate(lp_vars)}
    obj_items = [
        (var_to_col[id(var)], float(coeff))
        for var, coeff in (solver.prob.objective.items() if solver.prob and solver.prob.objective else [])
        if id(var) in var_to_col
    ]
    n_cols = len(lp_vars)
    players_by_pos = {pos: [p for p in players if pos_map.get(p) == pos] for pos in ("GK", "DEF", "MID", "FWD")}
    init_set = set(solver.initial_squad)

    out: Dict[Tuple[Optional[int], Optional[int]], Tuple[float, List[float]]] = {}
    for branch in wc_branches:
        active_wc = {w for w in branch if w is not None}
        squad = [int(p) for p in solver.initial_squad]
        if any(p not in allowed_player_set for p in squad):
            continue
        bank = opening_bank
        avail_ft = solver.initial_transfers
        ever_moved: Set[int] = set()
        originals = set(init_set)

        squads_by_t: Dict[int, List[int]] = {}
        s_by_t: Dict[int, List[int]] = {t: [] for t in gameweeks}
        r_by_t: Dict[int, List[int]] = {t: [] for t in gameweeks}
        u_by_t: Dict[int, int] = {}
        a_by_t: Dict[int, int] = {}
        bank_by_t: Dict[int, float] = {}
        starters_by_t: Dict[int, List[int]] = {}
        cap_by_t: Dict[int, Optional[int]] = {}
        ok_plan = True

        for t in gameweeks:
            a_by_t[t] = avail_ft
            if t in fh_internal:
                u_by_t[t] = 0
                squads_by_t[t] = list(squad)
                bank_by_t[t] = bank
                starters_by_t[t] = []
                cap_by_t[t] = None
                continue

            next_wc = min((w for w in active_wc if w > t), default=None)
            rem_w = [m for m in range(t, next_wc if next_wc else horizon_t + 1) if m not in fh_internal]
            if not rem_w:
                rem_w = [t]

            if t in active_wc:
                wc_squad = list(squad)
                wc_bank = bank
                for _ in range(15):
                    best_gain = 0.05
                    best_swap: Optional[Tuple[int, int, float]] = None
                    clubs_held: Dict[int, int] = {}
                    for q in wc_squad:
                        cl = club_map.get(q)
                        if cl is not None:
                            clubs_held[cl] = clubs_held.get(cl, 0) + 1
                    squad_set = set(wc_squad)
                    for p_out in wc_squad:
                        pos = pos_map[p_out]
                        sale_v = sell_price_init[p_out] if p_out in originals else buy_price[p_out]
                        cash_avail = wc_bank + sale_v
                        cl_out = club_map.get(p_out)
                        out_sc = sum(xp[(p_out, m)] for m in rem_w)
                        for p_in in players_by_pos[pos]:
                            if p_in in squad_set or p_in in ever_moved or p_in in no_buy_set:
                                continue
                            if any((p_in, m) in banned_squad_pairs for m in range(t, horizon_t + 1)):
                                continue
                            if buy_price[p_in] > cash_avail + 1e-9:
                                continue
                            cl_in = club_map.get(p_in)
                            if cl_in is not None and cl_in != cl_out and clubs_held.get(cl_in, 0) >= MAX_PLAYERS_PER_CLUB:
                                continue
                            gain = sum(xp[(p_in, m)] for m in rem_w) - out_sc
                            if gain > best_gain:
                                best_gain = gain
                                best_swap = (p_out, p_in, sale_v)
                    if not best_swap:
                        break
                    p_out, p_in, sale_v = best_swap
                    wc_bank = wc_bank + sale_v - buy_price[p_in]
                    wc_squad = [p_in if q == p_out else q for q in wc_squad]
                ins = [q for q in wc_squad if q not in squad]
                outs = [q for q in squad if q not in wc_squad]
                s_by_t[t] = ins
                r_by_t[t] = outs
                u_by_t[t] = len(ins)
                # Price only the final changes, not intermediate greedy swaps.
                bank += sum(sell_price_init[p] if p in originals else buy_price[p] for p in outs)
                bank -= sum(buy_price[p] for p in ins)
                squad = wc_squad
            else:
                min_gw1_req = int(getattr(solver, "min_transfers_gw1", 0) or 0) if t == 1 else 0
                max_moves = 0 if t in no_tr_internal else max(avail_ft, min_gw1_req)
                moves_done = 0
                for move_idx in range(min(max(2, min_gw1_req), max_moves)):
                    best_gain = -1e9 if (t == 1 and move_idx < min_gw1_req) else (1.1 if t == 1 else 0.3)
                    best_swap = None
                    clubs_held = {}
                    for q in squad:
                        cl = club_map.get(q)
                        if cl is not None:
                            clubs_held[cl] = clubs_held.get(cl, 0) + 1
                    squad_set = set(squad)
                    for p_out in squad:
                        if p_out in ever_moved:
                            continue
                        pos = pos_map[p_out]
                        sale_v = sell_price_init[p_out] if p_out in originals else buy_price[p_out]
                        cash_avail = bank + sale_v
                        cl_out = club_map.get(p_out)
                        out_sc = sum(xp[(p_out, m)] for m in rem_w)
                        for p_in in players_by_pos[pos]:
                            if p_in in squad_set or p_in in ever_moved or p_in in no_buy_set:
                                continue
                            if any((p_in, m) in banned_squad_pairs for m in range(t, horizon_t + 1)):
                                continue
                            if buy_price[p_in] > cash_avail + 1e-9:
                                continue
                            cl_in = club_map.get(p_in)
                            if cl_in is not None and cl_in != cl_out and clubs_held.get(cl_in, 0) >= MAX_PLAYERS_PER_CLUB:
                                continue
                            gain = sum(xp[(p_in, m)] for m in rem_w) - out_sc
                            if gain > best_gain:
                                best_gain = gain
                                best_swap = (p_out, p_in, sale_v)
                    if not best_swap:
                        break
                    p_out, p_in, sale_v = best_swap
                    bank = bank + sale_v - buy_price[p_in]
                    squad = [p_in if q == p_out else q for q in squad]
                    s_by_t[t].append(p_in)
                    r_by_t[t].append(p_out)
                    ever_moved.add(p_out)
                    ever_moved.add(p_in)
                    moves_done += 1
                u_by_t[t] = moves_done
                avail_ft = min(MAX_FREE_TRANSFERS, avail_ft - moves_done + 1)

            originals.intersection_update(squad)
            squads_by_t[t] = list(squad)
            bank_by_t[t] = bank
            st, cap = pick_lineup_and_cap(squad, t)
            if st is None:
                ok_plan = False
                break
            starters_by_t[t] = st
            cap_by_t[t] = cap

        if not ok_plan:
            continue

        bb_chosen: Set[int] = set()
        no_bb_set = set(getattr(solver, "no_bench_boost_gws", None) or [])
        if solver.bench_boost_gw > 0:
            bb_int = solver.bench_boost_gw - solver.start_gw + 1
            if 1 <= bb_int <= horizon_t:
                bb_chosen.add(bb_int)
        else:
            for half_lo, half_hi, used_flag in ((1, 19, bb_used_1), (20, 38, bb_used_2)):
                if used_flag == 0:
                    cand_ts = [
                        t for t in gameweeks
                        if half_lo <= (solver.start_gw + t - 1) <= half_hi
                        and t not in fh_internal
                        and t not in active_wc
                        and (solver.start_gw + t - 1) != solver.triple_captain_gw
                        and (solver.start_gw + t - 1) not in no_bb_set
                    ]
                    if cand_ts:
                        best_bb_t = max(
                            cand_ts,
                            key=lambda m: sum(xp[(q, m)] for q in squads_by_t[m] if q not in set(starters_by_t[m])),
                        )
                        bb_chosen.add(best_bb_t)

        vec = [0.0] * n_cols

        def _set(var_obj: Optional[pulp.LpVariable], val: float) -> None:
            if var_obj is not None:
                col_i = var_to_col.get(id(var_obj))
                if col_i is not None:
                    vec[col_i] = val

        originals = set(init_set)
        for t in gameweeks:
            is_wc = t in active_wc
            originals.intersection_update(squads_by_t[t])
            for q in originals:
                _set(solver.variables["original_holding"].get((q, t)), 1.0)
            for q in squads_by_t[t]:
                _set(solver.variables["x"].get((q, t)), 1.0)
            for q in starters_by_t[t]:
                _set(solver.variables["y"].get((q, t)), 1.0)
            if cap_by_t[t] is not None:
                _set(solver.variables["c"].get((cap_by_t[t], t)), 1.0)
            for q in s_by_t[t]:
                _set(solver.variables["s"].get((q, t)), 1.0)
            for q in r_by_t[t]:
                _set(solver.variables["r"].get((q, t)), 1.0)
            _set(solver.variables["u"].get(t), float(u_by_t[t]))
            _set(solver.variables["A"].get(t), float(a_by_t[t]))
            _set(solver.variables["bank"].get(t), float(bank_by_t[t]))
            _set(solver.variables["penalty_transfers"].get(t), 0.0)
            _set(solver.variables["first_gw_penalty_transfers"].get(t), 0.0 if is_wc else float(u_by_t[t]))
            _set(solver.variables.get("wildcard", {}).get(t), 1.0 if is_wc else 0.0)
            _set(solver.variables.get("bench_boost", {}).get(t), 1.0 if t in bb_chosen else 0.0)
            if "wasted_5th_ft" in solver.variables and t in solver.variables["wasted_5th_ft"]:
                w5 = max(0, a_by_t[t] - (MAX_FREE_TRANSFERS - 1) - u_by_t[t] - (MAX_FREE_TRANSFERS if is_wc else 0))
                _set(solver.variables["wasted_5th_ft"].get(t), float(w5))
            if t in bb_chosen:
                st_set = set(starters_by_t[t])
                bb_pts = 0.0
                for q in squads_by_t[t]:
                    if q not in st_set and xp[(q, t)] > 0.0:
                        bb_pts += xp[(q, t)]
                        idx_z = name_to_idx.get(f"z_bb_{q}_{t}")
                        if idx_z is not None:
                            vec[idx_z] = 1.0
                _set(solver.variables.get("bench_boost_points", {}).get(t), bb_pts)

        if "round_trip_excess" in solver.variables:
            for p_id, rt_var in solver.variables["round_trip_excess"].items():
                if p_id in allowed_player_set:
                    cnt = sum(
                        (1 if p_id in s_by_t[t] else 0) + (1 if p_id in r_by_t[t] else 0)
                        for t in gameweeks
                        if t >= 2 and t not in fh_internal
                    )
                    wc_cnt = sum(1 for t in active_wc if t >= 2 and t not in fh_internal)
                    _set(rt_var, float(max(0, cnt - 1 - wc_cnt)))

        raw_obj = sum(coeff * vec[idx] for idx, coeff in obj_items)
        out[branch] = (raw_obj, vec)

    return out


def _assign_solution(
    solver: "FPLSolver",
    lp_vars: Sequence[pulp.LpVariable],
    col_values: Sequence[float],
    proven_optimal: bool,
) -> None:
    for i, var in enumerate(lp_vars):
        var.varValue = float(col_values[i])
    solver.prob.status = pulp.LpStatusOptimal
    solver.prob.sol_status = (
        pulp.LpSolutionOptimal if proven_optimal else pulp.LpSolutionIntegerFeasible
    )
    solver.proven_optimal = proven_optimal


def solve_fpl_highs_exact(
    solver: "FPLSolver",
    time_limit: Optional[float] = None,
    threads: Optional[int] = None,
    mip_gap: Optional[float] = None,
) -> bool:
    """Solve an `FPLSolver` MILP via tightened LP bounding + parallel kernel MIPs.

    Guarantees global optimality within `mip_gap` (or exact 0% optimality when
    `mip_gap` is `None` or `0`) by checking the kernel solution directly against the
    full-pool LP upper bound `U_global = max_b U_LP(b)`, and falling back to the
    warm-started full pool whenever needed.

    Args:
        solver: Built `FPLSolver` instance.
        time_limit: Maximum wall-clock seconds.
        threads: Total worker thread budget for this solve.
        mip_gap: Relative optimality gap target (None or 0 solves to exact optimum).

    Returns:
        True if a feasible solution was found, False otherwise.
    """
    t0 = time.perf_counter()
    budget_s = float(time_limit) if time_limit is not None else 90.0
    effective_gap = float(mip_gap) if (mip_gap is not None and mip_gap > 1e-6) else 1e-6
    worker_threads = max(1, int(threads or getattr(solver, "solver_threads", 0) or 4))

    apply_tight_bench_boost_constraints(solver)

    # Small models (unit tests, single-GW lineups, or draft pools <= 65 players) solve
    # directly in milliseconds without needing decomposition.
    all_players = [int(p) for p in solver.players["element"].tolist()] if solver.players is not None else []
    if (
        len(all_players) <= KERNEL_MIN_FULL_SOLVE_PLAYERS
        or solver.T <= 1
        or not solver.initial_squad
    ):
        st = solve_pulp_milp_highs(
            solver.prob,
            mip_gap=mip_gap,
            time_limit=budget_s,
            threads=1,
        )
        solver.proven_optimal = solver.prob.sol_status == pulp.LpSolutionOptimal
        return st == pulp.LpStatusOptimal

    h_base, lp_vars, var_to_col, integrality = build_highs_from_pulp(solver.prob)
    base_lp = h_base.getLp()
    n_cols = len(lp_vars)
    gameweeks = list(range(1, solver.T + 1))

    wc_branches = _enumerate_wildcard_branches(solver)
    wc_var_idx = {
        t: var_to_col[id(solver.variables["wildcard"][t])]
        for t in gameweeks
        if t in solver.variables.get("wildcard", {}) and id(solver.variables["wildcard"][t]) in var_to_col
    }

    def eval_branch_lp(
        branch: Tuple[Optional[int], Optional[int]],
    ) -> Optional[Tuple[float, Tuple[Optional[int], Optional[int]], List[float], List[float]]]:
        active_wc = {w for w in branch if w is not None}
        hlp = highspy.Highs()
        hlp.setOptionValue("output_flag", False)
        hlp.setOptionValue("parallel", "off")
        hlp.passModel(base_lp)
        rem = max(0.5, budget_s - (time.perf_counter() - t0))
        hlp.setOptionValue("time_limit", rem)
        if wc_var_idx:
            fix_idx = [wc_var_idx[t] for t in gameweeks if t in wc_var_idx]
            fix_val = [1.0 if t in active_wc else 0.0 for t in gameweeks if t in wc_var_idx]
            hlp.changeColsBounds(len(fix_idx), fix_idx, fix_val, fix_val)
        hlp.run()
        st_lp = hlp.getModelStatus()
        if st_lp != highspy.HighsModelStatus.kOptimal:
            return None
        u_b = -float(hlp.getObjectiveValue())
        sol = hlp.getSolution()
        return (u_b, branch, list(sol.col_value), list(sol.col_dual))

    if len(wc_branches) == 1 or worker_threads == 1:
        lp_raw = [eval_branch_lp(b) for b in wc_branches]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(worker_threads, len(wc_branches))) as pool:
            lp_raw = list(pool.map(eval_branch_lp, wc_branches))

    lp_valid = [r for r in lp_raw if r is not None]
    if not lp_valid:
        if time.perf_counter() - t0 >= budget_s - 0.05:
            solver.prob.status = pulp.LpStatusNotSolved
        else:
            solver.prob.status = pulp.LpStatusInfeasible
        solver.proven_optimal = False
        return False

    lp_valid.sort(key=lambda r: r[0], reverse=True)
    u_global = lp_valid[0][0]

    # Fast exit if the top LP relaxation is already integer-feasible!
    top_col_val = lp_valid[0][2]
    int_viol = max(
        (abs(top_col_val[i] - round(top_col_val[i])) for i, vt in enumerate(integrality) if vt == highspy.HighsVarType.kInteger),
        default=0.0,
    )
    if int_viol <= 1e-5:
        _assign_solution(solver, lp_vars, top_col_val, proven_optimal=True)
        return True

    must_keep: Set[int] = {int(p) for p in (solver.initial_squad or [])}
    for entries in (
        solver.forced_lineup_players,
        solver.forced_bench_players,
        solver.forced_squad_players,
        solver.forced_captain_players,
        solver.forced_vice_captain_players,
    ):
        for pid, _ in (entries or []):
            must_keep.add(int(pid))
    for pid in (getattr(solver, "fodder_only_players", None) or ()):
        must_keep.add(int(pid))

    x_vars = solver.variables["x"]
    name_to_idx = {v.name: i for i, v in enumerate(lp_vars)}
    player_zero_vars: Dict[int, List[int]] = {}
    for pid in all_players:
        idxs: List[int] = []
        for vdict_name in ("x", "y", "c", "s", "r"):
            vd = solver.variables.get(vdict_name, {})
            for t in gameweeks:
                v = vd.get((pid, t))
                if v is not None and id(v) in var_to_col:
                    idxs.append(var_to_col[id(v)])
        rt_v = solver.variables.get("round_trip_excess", {}).get(pid)
        if rt_v is not None and id(rt_v) in var_to_col:
            idxs.append(var_to_col[id(rt_v)])
        for t in gameweeks:
            idx_z = name_to_idx.get(f"z_bb_{pid}_{t}")
            if idx_z is not None:
                idxs.append(idx_z)
        player_zero_vars[pid] = idxs

    def active_kernel_for(cv: Sequence[float], cd: Sequence[float]) -> Set[int]:
        active_p = set(must_keep)
        rc: Dict[int, float] = {}
        for pid in all_players:
            x_cols = [var_to_col[id(x_vars[(pid, t)])] for t in gameweeks if (pid, t) in x_vars and id(x_vars[(pid, t)]) in var_to_col]
            if not x_cols:
                continue
            if max(cv[c_i] for c_i in x_cols) > 1e-5:
                active_p.add(pid)
            else:
                rc[pid] = min(cd[c_i] for c_i in x_cols)
        for pid, _ in sorted(rc.items(), key=lambda kv: kv[1])[:KERNEL_REDUCED_COST_BUFFER]:
            active_p.add(pid)
        return active_p

    def solve_branch_kernel_mip(
        lp_entry: Tuple[float, Tuple[Optional[int], Optional[int]], List[float], List[float]],
        warm_map: Dict[Tuple[Optional[int], Optional[int]], Tuple[float, List[float]]],
        mip_gap_branch: float,
    ) -> Optional[Tuple[float, List[float], Tuple[Optional[int], Optional[int]], bool]]:
        rem_b = budget_s - (time.perf_counter() - t0)
        if rem_b <= 0.1:
            return None
        _u_b, branch, b_col_val, b_col_dual = lp_entry
        active_wc = {w for w in branch if w is not None}
        active_p = active_kernel_for(b_col_val, b_col_dual)

        hb = highspy.Highs()
        hb.setOptionValue("output_flag", False)
        hb.setOptionValue("parallel", "off")
        hb.passModel(base_lp)
        hb.changeColsIntegrality(n_cols, list(range(n_cols)), integrality)

        fix_idx: List[int] = []
        fix_lb: List[float] = []
        fix_ub: List[float] = []
        for pid in all_players:
            if pid not in active_p:
                p_idxs = player_zero_vars[pid]
                fix_idx.extend(p_idxs)
                fix_lb.extend([0.0] * len(p_idxs))
                fix_ub.extend([0.0] * len(p_idxs))
        for t in gameweeks:
            if t in wc_var_idx:
                val = 1.0 if t in active_wc else 0.0
                fix_idx.append(wc_var_idx[t])
                fix_lb.append(val)
                fix_ub.append(val)
        if fix_idx:
            hb.changeColsBounds(len(fix_idx), fix_idx, fix_lb, fix_ub)

        if branch in warm_map:
            ws = highspy.HighsSolution()
            ws.col_value = warm_map[branch][1]
            hb.setSolution(ws)

        hb.setOptionValue("mip_rel_gap", mip_gap_branch)
        hb.setOptionValue("time_limit", max(0.5, rem_b))
        hb.run()
        st = hb.getModelStatus()
        if st in (
            highspy.HighsModelStatus.kOptimal,
            highspy.HighsModelStatus.kTimeLimit,
            highspy.HighsModelStatus.kObjectiveBound,
            highspy.HighsModelStatus.kObjectiveTarget,
        ) and hb.getInfo().primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible:
            return (
                -float(hb.getObjectiveValue()),
                list(hb.getSolution().col_value),
                branch,
                st == highspy.HighsModelStatus.kOptimal,
            )
        return None

    wave1 = [e for e in lp_valid if (u_global - e[0]) / max(1.0, abs(u_global)) <= 0.015][:3]
    if not wave1:
        wave1 = lp_valid[:1]

    union_active = set(must_keep)
    for _, _, cv, cd in wave1:
        union_active |= active_kernel_for(cv, cd)

    warm_w1 = _build_branch_warm_starts(solver, lp_vars, var_to_col, [e[1] for e in wave1], union_active)
    branch_gap = min(effective_gap * 0.25, 0.0025) if effective_gap > 1e-5 else 0.0

    if len(wave1) == 1 or worker_threads == 1:
        w1_res = [solve_branch_kernel_mip(e, warm_w1, branch_gap) for e in wave1]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(worker_threads, len(wave1))) as pool:
            futs = [pool.submit(solve_branch_kernel_mip, e, warm_w1, branch_gap) for e in wave1]
            w1_res = [f.result() for f in futs]

    valid_sols = [r for r in w1_res if r is not None]
    best_sol = max(valid_sols, key=lambda r: r[0]) if valid_sols else None

    wave1_branches = {e[1] for e in wave1}
    wave2 = [
        e for e in lp_valid
        if e[1] not in wave1_branches
        and (best_sol is None or e[0] > best_sol[0] + max(0.5, 0.002 * abs(best_sol[0])))
    ]
    if (
        wave2
        and (time.perf_counter() - t0) < budget_s - 0.2
        and (best_sol is None or (u_global - best_sol[0]) / max(1.0, abs(best_sol[0])) > effective_gap)
    ):
        if len(wave2) == 1 or worker_threads == 1:
            w2_res = [solve_branch_kernel_mip(e, {}, branch_gap) for e in wave2]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(worker_threads, len(wave2))) as pool:
                futs = [pool.submit(solve_branch_kernel_mip, e, {}, branch_gap) for e in wave2]
                w2_res = [f.result() for f in futs]
        for r in w2_res:
            if r is not None:
                valid_sols.append(r)
        best_sol = max(valid_sols, key=lambda r: r[0]) if valid_sols else None

    if best_sol is not None:
        z_best, best_vec, _chosen_wc, _branch_opt = best_sol
        global_gap = (u_global - z_best) / max(1.0, abs(z_best))
        if global_gap <= effective_gap:
            _assign_solution(solver, lp_vars, best_vec, proven_optimal=True)
            logger.debug(
                "Fast exact solve proven globally optimal (gap=%.3f%% <= %.3f%%) in %.2fs",
                global_gap * 100,
                effective_gap * 100,
                time.perf_counter() - t0,
            )
            return True

    # Fallback: solve full 160-player model warm-started with best kernel solution
    rem_full = budget_s - (time.perf_counter() - t0)
    if rem_full <= 0.05:
        if best_sol is not None:
            _assign_solution(solver, lp_vars, best_sol[1], proven_optimal=False)
            return True
        solver.prob.status = pulp.LpStatusNotSolved
        solver.proven_optimal = False
        return False

    h_base.changeColsIntegrality(n_cols, list(range(n_cols)), integrality)
    if best_sol is not None:
        ws = highspy.HighsSolution()
        ws.col_value = best_sol[1]
        h_base.setSolution(ws)
    h_base.setOptionValue("mip_rel_gap", effective_gap if mip_gap is not None else 0.0)
    h_base.setOptionValue("time_limit", max(0.1, rem_full))
    h_base.run()

    f_status = h_base.getModelStatus()
    has_full_primal = h_base.getInfo().primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
    if f_status == highspy.HighsModelStatus.kOptimal:
        _assign_solution(solver, lp_vars, list(h_base.getSolution().col_value), proven_optimal=True)
        return True
    if has_full_primal:
        _assign_solution(solver, lp_vars, list(h_base.getSolution().col_value), proven_optimal=False)
        return True
    if best_sol is not None:
        _assign_solution(solver, lp_vars, best_sol[1], proven_optimal=False)
        return True

    solver.prob.status = (
        pulp.LpStatusInfeasible
        if f_status in (highspy.HighsModelStatus.kInfeasible, highspy.HighsModelStatus.kUnboundedOrInfeasible)
        else pulp.LpStatusNotSolved
    )
    solver.proven_optimal = False
    return False
