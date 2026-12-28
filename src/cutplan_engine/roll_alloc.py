"""Roll allocation with CP-SAT (plan 6.4).

Given lays (plies, ply length, marker width) and rolls, decide how many
plies of each lay come from each roll. A ply is never spliced: it comes
whole from one roll. Each colour is an independent model.

    x[r,l]  plies of lay l from roll r      (0..min(plies_l, len_r // ply_l))
    a[r,l]  roll r used on lay l
    o[r]    roll r opened
    z[l,g]  lay l uses shade lot g          (only if shade mixing is off)

Leftover of an opened roll, rem[r] = len[r] - sum_l x[r,l]*ply[l]:
below min_reusable_remnant it is waste, above it a reusable remnant.

    minimise  WASTE_W * waste + REUSE_W * reusable
            + ROLL_OPEN_MM * rolls opened + ROLL_LAY_MM * roll-lay pairs
            - LEFTOVER_PCT % of the leftover fabric used

A leftover of an earlier order that goes back to the store again costs
nothing: it was a leftover before.

Go recomputes remnants and checks everything (go/internal/validate).
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from ortools.sat.python import cp_model

from .contracts import AllocateRules, Allocation, LayIn, RollIn

WASTE_W = 10  # 1 mm of waste remnant
REUSE_W = 1  # 1 mm of reusable remnant (goes back to store, not lost)
ROLL_OPEN_MM = 500  # opening a roll that could have stayed closed
ROLL_LAY_MM = 100  # moving a roll between lays (handling)
LEFTOVER_PCT = 10  # credit per 100 mm of an earlier order's fabric used
INTERLEAVE_SUBSOLVERS = 8
# Deterministic time units per second of time limit. Measured ~6 units/s on
# an Apple M-series laptop; 4 leaves room so the deterministic limit, not
# the wall clock, normally stops the search (and the result is repeatable).
DET_PER_SECOND = 4.0


@dataclass
class Result:
    status: str  # ok | infeasible | timeout
    solver_status: str  # optimal | feasible | unknown
    message: str
    allocations: list[Allocation]
    objective: float | None
    best_bound: float | None
    wall_time_s: float


def _eligible(lay: LayIn, roll: RollIn) -> bool:
    return (
        roll.colour == lay.colour
        and roll.usable_width_mm >= lay.width_mm
        and roll.length_mm >= lay.ply_length_mm
    )


def solve(
    lays: Sequence[LayIn],
    rolls: Sequence[RollIn],
    rules: AllocateRules,
    time_limit_s: float,
    seed: int,
    workers: int = 1,
    hint: Sequence[Allocation] | None = None,
) -> Result:
    start = time.monotonic()
    problems = precheck(lays, rolls, rules)
    if problems:
        return Result("infeasible", "unknown", "; ".join(problems), [], None, None, 0.0)

    by_colour: dict[str, list[LayIn]] = defaultdict(list)
    for lay in lays:
        by_colour[lay.colour].append(lay)
    sizes = {
        c: sum(1 for lay in ls for r in rolls if _eligible(lay, r)) for c, ls in by_colour.items()
    }
    total = sum(sizes.values()) or 1
    hints = {(h.roll_id, h.lay_id): h.plies for h in hint or []}

    allocations: list[Allocation] = []
    statuses: list[str] = []
    objective = bound = 0.0
    messages: list[str] = []
    for colour in sorted(by_colour):
        cl = by_colour[colour]
        cr = [r for r in rolls if r.colour == colour]
        # Share the time limit by model size; each colour gets at least 1 s.
        tl = max(1.0, time_limit_s * sizes[colour] / total)
        start_from = hints or greedy(cl, cr, rules)
        r = _solve_colour(cl, cr, rules, tl, seed, workers, start_from)
        statuses.append(r.status)
        if r.status != "ok":
            problems.append(f"{colour}: {r.message}")
            continue
        if r.message:
            messages.append(f"{colour}: {r.message}")
        allocations += r.allocations
        objective += r.objective or 0.0
        bound += r.best_bound or 0.0
        if r.solver_status != "optimal":
            statuses[-1] = "feasible"
    elapsed = time.monotonic() - start
    for bad in ("infeasible", "timeout"):
        if bad in statuses:
            return Result(bad, "unknown", "; ".join(problems), [], None, None, elapsed)
    return Result(
        status="ok",
        solver_status="feasible" if "feasible" in statuses else "optimal",
        message="; ".join(messages),
        allocations=allocations,
        objective=objective,
        best_bound=bound,
        wall_time_s=elapsed,
    )


def _solve_colour(
    lays: Sequence[LayIn],
    rolls: Sequence[RollIn],
    rules: AllocateRules,
    time_limit_s: float,
    seed: int,
    workers: int,
    hints: dict[tuple[str, str], int],
) -> Result:
    start = time.monotonic()
    m = cp_model.CpModel()
    x: dict[tuple[int, int], cp_model.IntVar] = {}
    a: dict[tuple[int, int], cp_model.IntVar] = {}
    ubs: dict[tuple[int, int], int] = {}
    for ri, r in enumerate(rolls):
        for li, lay in enumerate(lays):
            if not _eligible(lay, r):
                continue
            ub = min(lay.plies, r.length_mm // lay.ply_length_mm)
            ubs[ri, li] = ub
            x[ri, li] = m.new_int_var(0, ub, f"x[{r.roll_id},{lay.lay_id}]")
            a[ri, li] = m.new_bool_var(f"a[{r.roll_id},{lay.lay_id}]")
            m.add(x[ri, li] <= ub * a[ri, li])
            m.add(x[ri, li] >= a[ri, li])

    for li, lay in enumerate(lays):
        m.add(sum(x[k] for k in x if k[1] == li) == lay.plies)

    # Hinted plies per eligible pair (0 where the hint says nothing).
    hv = {k: min(hints.get((rolls[k[0]].roll_id, lays[k[1]].lay_id), 0), ubs[k]) for k in x}
    # Only a start that covers every lay is given: OR-Tools 9.15 aborts the
    # whole process when a model is infeasible and its hint is not complete.
    hinting = all(sum(hv[k] for k in x if k[1] == li) == lay.plies for li, lay in enumerate(lays))
    lots = sorted({r.shade_lot for r in rolls})
    if not rules.allow_shade_mix_in_lay:
        for li in range(len(lays)):
            z = {g: m.new_bool_var(f"z[{li},{g}]") for g in lots}
            m.add_exactly_one(z.values())
            hinted = {rolls[k[0]].shade_lot for k in x if k[1] == li and hv[k] > 0}
            for g, zv in z.items():
                m.add_hint(zv, 1 if g in hinted else 0)
            for (ri, lj), av in a.items():
                if lj == li:
                    m.add_implication(av, z[rolls[ri].shade_lot])

    cost: list[cp_model.LinearExprT] = []
    for ri, r in enumerate(rolls):
        keys = [k for k in x if k[0] == ri]
        if not keys:
            continue
        o = m.new_bool_var(f"o[{r.roll_id}]")
        m.add(sum(a[k] for k in keys) <= rules.max_lays_per_roll)
        for k in keys:
            m.add_implication(a[k], o)
        m.add(o <= sum(a[k] for k in keys))
        used = sum(x[k] * lays[k[1]].ply_length_mm for k in keys)
        m.add(used <= r.length_mm)
        rem = m.new_int_var(0, r.length_mm, f"rem[{r.roll_id}]")
        m.add(rem == r.length_mm * o - used)
        reuse = m.new_int_var(0, r.length_mm, f"reuse[{r.roll_id}]")
        big = m.new_bool_var(f"big[{r.roll_id}]")
        m.add(reuse <= rem)
        m.add(reuse <= r.length_mm * big)
        m.add(rem >= rules.min_reusable_remnant_mm).only_enforce_if(big)
        # waste = rem - reuse; reusable = reuse
        reuse_w = 0 if r.leftover else REUSE_W
        cost += [WASTE_W * rem, (reuse_w - WASTE_W) * reuse, ROLL_OPEN_MM * o]
        if r.leftover:
            cost += [-(lays[k[1]].ply_length_mm * LEFTOVER_PCT // 100) * x[k] for k in keys]
        cost += [ROLL_LAY_MM * a[k] for k in keys]
        # Hint every variable, so a complete hint is a complete solution.
        h_used = sum(hv[k] * lays[k[1]].ply_length_mm for k in keys)
        h_open = any(hv[k] > 0 for k in keys)
        h_rem = max(r.length_mm - h_used, 0) if h_open else 0
        h_big = h_open and h_rem >= rules.min_reusable_remnant_mm
        for k in keys:
            m.add_hint(x[k], hv[k])
            m.add_hint(a[k], 1 if hv[k] > 0 else 0)
        m.add_hint(o, int(h_open))
        m.add_hint(rem, h_rem)
        m.add_hint(big, int(h_big))
        m.add_hint(reuse, h_rem if h_big else 0)

    m.minimize(sum(cost))
    if not hinting:
        m.clear_hints()
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit_s
    s.parameters.random_seed = seed
    if workers <= 1:
        # Reproducible: several subsolvers (incl. LNS) interleaved in a fixed
        # order, stopped by deterministic time. A single plain worker never
        # improves much on the greedy start (synthetic 145-roll order: 32.6 m
        # waste vs 13.9 m).
        s.parameters.interleave_search = True
        s.parameters.num_workers = INTERLEAVE_SUBSOLVERS
        s.parameters.max_deterministic_time = DET_PER_SECOND * time_limit_s
    else:
        s.parameters.num_workers = workers
    st = s.solve(m)
    elapsed = time.monotonic() - start
    wall_stop = workers <= 1 and elapsed >= 0.97 * time_limit_s
    if st in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
        return Result(
            "infeasible", "unknown", _explain(lays, rolls, rules), [], None, None, elapsed
        )
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Result(
            "timeout",
            "unknown",
            f"no allocation found within {time_limit_s:g} s",
            [],
            None,
            None,
            elapsed,
        )
    out = [
        Allocation(lay_id=lays[li].lay_id, roll_id=rolls[ri].roll_id, plies=s.value(v))
        for (ri, li), v in sorted(x.items(), key=lambda kv: (kv[0][1], kv[0][0]))
        if s.value(v) > 0
    ]
    return Result(
        "ok",
        "optimal" if st == cp_model.OPTIMAL else "feasible",
        ""
        if st == cp_model.OPTIMAL
        else "time limit reached; allocation may not be optimal"
        + ("; stopped by the wall clock, so a rerun may differ" if wall_stop else ""),
        out,
        round(s.objective_value),
        round(s.best_objective_bound),
        elapsed,
    )


def greedy(
    lays: Sequence[LayIn], rolls: Sequence[RollIn], rules: AllocateRules
) -> dict[tuple[str, str], int]:
    """A quick allocation to start the search from (same idea as Go's
    heuristics.AllocateRolls, used when the request carries no hint).
    Longest lays first; each takes the smallest shade lot that covers it,
    leftovers of earlier orders before new fabric; within it, a roll that
    finishes the lay with the least leftover, else the roll giving the most
    plies. May be incomplete: the solver treats it only as a hint."""
    left = {r.roll_id: r.length_mm for r in rolls}
    nlays = dict.fromkeys(left, 0)
    out: dict[tuple[str, str], int] = {}
    for lay in sorted(lays, key=lambda x: (-x.plies * x.ply_length_mm, x.lay_id)):
        ok = [r for r in rolls if _eligible(lay, r) and nlays[r.roll_id] < rules.max_lays_per_roll]
        if not rules.allow_shade_mix_in_lay:
            cap: dict[str, int] = defaultdict(int)
            for r in ok:
                cap[r.shade_lot] += left[r.roll_id] // lay.ply_length_mm
            if not cap:
                continue
            old = {r.shade_lot for r in ok if r.leftover}
            covering = [g for g in sorted(cap) if cap[g] >= lay.plies]
            lot = (
                min(covering, key=lambda g: (g not in old, cap[g]))
                if covering
                else max(sorted(cap), key=lambda g: cap[g])
            )
            ok = [r for r in ok if r.shade_lot == lot]
        need = lay.plies
        while need > 0:
            cands = [
                r
                for r in ok
                if left[r.roll_id] >= lay.ply_length_mm and (r.roll_id, lay.lay_id) not in out
            ]
            if not cands:
                break

            def score(
                r: RollIn, need: int = need, ply: int = lay.ply_length_mm
            ) -> tuple[int, int, str]:
                p = min(need, left[r.roll_id] // ply)
                rest = left[r.roll_id] - p * ply
                covers = p == need
                # Prefer: covers the rest of the lay with least leftover; else most plies.
                return (0 if covers else 1, rest if covers else -p, r.roll_id)

            best = min(cands, key=score)
            p = min(need, left[best.roll_id] // lay.ply_length_mm)
            out[best.roll_id, lay.lay_id] = p
            left[best.roll_id] -= p * lay.ply_length_mm
            nlays[best.roll_id] += 1
            need -= p
    return out


def precheck(lays: Sequence[LayIn], rolls: Sequence[RollIn], rules: AllocateRules) -> list[str]:
    """Cheap necessary conditions, with messages a planner understands."""
    problems: list[str] = []
    for lay in lays:
        ok = [r for r in rolls if _eligible(lay, r)]
        if not ok:
            problems.append(
                f"lay {lay.lay_id}: no {lay.colour} roll is at least "
                f"{lay.width_mm / 10:g} cm wide and {lay.ply_length_mm / 1000:g} m long"
            )
            continue
        cap = sum(r.length_mm // lay.ply_length_mm for r in ok)
        if cap < lay.plies:
            problems.append(
                f"lay {lay.lay_id}: suitable rolls give only {cap} of {lay.plies} plies"
            )
            continue
        if not rules.allow_shade_mix_in_lay:
            by_lot: dict[str, int] = defaultdict(int)
            for r in ok:
                by_lot[r.shade_lot] += r.length_mm // lay.ply_length_mm
            if max(by_lot.values()) < lay.plies:
                problems.append(
                    f"lay {lay.lay_id}: no single shade lot gives {lay.plies} plies "
                    f"(best {max(by_lot.values())}); split the lay or allow shade mixing"
                )
    colours = {lay.colour for lay in lays}
    for c in sorted(colours):
        need = sum(lay.plies * lay.ply_length_mm for lay in lays if lay.colour == c)
        have = sum(r.length_mm for r in rolls if r.colour == c)
        if need > have:
            problems.append(f"{c}: lays need {need / 1000:.1f} m, rolls have {have / 1000:.1f} m")
    return problems


def _explain(lays: Sequence[LayIn], rolls: Sequence[RollIn], rules: AllocateRules) -> str:
    need = sum(lay.plies * lay.ply_length_mm for lay in lays)
    have = sum(r.length_mm for r in rolls)
    return (
        f"rolls cannot be cut into these lays without splicing "
        f"(lays need {need / 1000:.1f} m of {have / 1000:.1f} m; ply-length offcuts, "
        f"shade lots or the limit of {rules.max_lays_per_roll} lays per roll prevent it)"
    )
