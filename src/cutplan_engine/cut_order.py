"""Cut order planning with CP-SAT (plan 6.3).

For each colour, choose how many plies to cut with each marker so every
size lands inside its shipment tolerance, at least cost:

    fabric        sum_m p[m] * (length[m] + end_loss)
  + lay setup     lay_setup_cost * sum_m k[m]
  + marker cost   marker_cost * sum_m use[m]
  + overcut       OVERCUT_MM * garments above the ordered quantity

p[m] plies of marker m are spread over k[m] lays of at most max_plies
each. All quantities are integers (mm, garments).

Colours are independent, unless the rules allow several in one lay
(allow_colour_mix_in_lay): then k[m] and use[m] are shared by the colours,
and the plies of all colours together fill the lays. Each colour's part of
such a stack is a lay of its own in the answer, with the same stack_id. Each
colour after the first in a lay costs colour_change_cost_mm.

A few markers are solved in one model. With many (more than BIG_POOL for a
colour) that model is too big to search well, so subset search takes over:
solve again and again with the best plan's markers and a small random
choice of the others, keeping the best plan. A linear program gives the
lower bound (see _subset_search).

The Go side uses the same cost function to compare this plan with its
heuristic, so keep the two in step (go/internal/plancost).
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from ortools.linear_solver import pywraplp
from ortools.sat.python import cp_model

from .contracts import ColourQty, CutOrderRules, HintLay, LayOut, MarkerIn, OrderIn
from .swap_markers import SwapMarkers
from .two_lays import TwoLays

OVERCUT_MM = 1  # tie-breaker: do not overproduce without reason
_EPS = 1e-9
BIG_POOL = 100  # usable markers per colour above which subset search is used
SUBSET = 30  # other markers tried in each round of subset search
ROUND_S = 0.5  # deterministic seconds per round
SHARED_ROUND_S = 1.0  # the same when the colours are planned together
SWAP_S = 2.0  # deterministic seconds of marker swaps after such a round
# Clock time per deterministic second, building the models included: about 1.2
# measured. Set above that, so the deterministic limit ends the search and
# equal inputs give equal plans; the clock only stops a slow or busy computer,
# and then plans can differ.
DET_COST = 1.5
EXPLAIN_S = 8.0  # for saying why there is no plan
CLOCK = "; stopped by the wall clock, so a rerun may differ"  # Go looks for this text
REBUILD_S = 0.5  # deterministic seconds of rebuild() after a round without gain
HINT_AFTER = 1 / 3  # share of the time after which a better hint replaces the plan


def qty_bounds(q: int, over_pct: float, under_pct: float) -> tuple[int, int]:
    """Same rule as Go domain.QtyBounds."""
    lo = max(0, math.ceil(q * (1 - under_pct / 100) - _EPS))
    hi = math.floor(q * (1 + over_pct / 100) + _EPS)
    return lo, hi


@dataclass
class Result:
    status: str  # ok | infeasible | timeout
    solver_status: str  # optimal | feasible | unknown
    message: str
    lays: list[LayOut]
    objective: float | None
    best_bound: float | None
    wall_time_s: float
    det_time: float = 0.0  # deterministic solver time used


def split_plies(plies: int, lays: int) -> list[int]:
    """Spread plies over lays as evenly as possible, larger lays first."""
    base, extra = divmod(plies, lays)
    return [base + 1] * extra + [base] * (lays - extra)


def solve(
    order: OrderIn,
    markers: Sequence[MarkerIn],
    rules: CutOrderRules,
    time_limit_s: float,
    seed: int,
    workers: int = 1,
    hint: Sequence[HintLay] | None = None,
) -> Result:
    if rules.allow_colour_mix_in_lay:
        if len(order.colours) > 1:
            return _shared_search(order, markers, rules, time_limit_s, seed, workers, hint)
        rules = _own_lays(rules)
    if any(len(_usable(c, order, markers, rules.min_plies)) > BIG_POOL for c in order.colours):
        found = _subset_search(order, markers, rules, time_limit_s, seed, workers, hint)
        if found is not None:
            return found
    return _solve_model(order, markers, rules, time_limit_s, seed, workers, hint)


def _solve_model(
    order: OrderIn,
    markers: Sequence[MarkerIn],
    rules: CutOrderRules,
    time_limit_s: float,
    seed: int,
    workers: int = 1,
    hint: Sequence[HintLay] | None = None,
    explain: bool = True,
    det_limit: float | None = None,
) -> Result:
    """All the given markers in one CP-SAT model. det_limit is the limit in
    deterministic seconds; by default it ends the search before the clock."""
    start = time.monotonic()
    model = cp_model.CpModel()
    ply_len = {m.marker_id: m.length_mm + rules.end_loss_per_ply_mm for m in markers}
    p: dict[tuple[str, str], cp_model.IntVar] = {}
    k: dict[tuple[str, str], cp_model.IntVar] = {}
    use: dict[tuple[str, str], cp_model.IntVar] = {}
    has: dict[tuple[str, str], cp_model.IntVar] = {}  # shared lays: is p above 0
    changes: dict[str, cp_model.IntVar] = {}  # shared lays: further colours, per marker
    p_ub: dict[tuple[str, str], int] = {}
    cost_terms: list[cp_model.LinearExprT] = []
    problems: list[str] = []
    shared = rules.allow_colour_mix_in_lay
    least = 1 if shared else rules.min_plies  # plies of one colour in a lay

    def add_lays(group: str, m: MarkerIn, plies: cp_model.LinearExprT, p_max: int) -> None:
        """The lays that hold these plies of marker m. A group is a colour,
        or "" for all colours together."""
        key = (group, m.marker_id)
        k_max = math.ceil(p_max / rules.max_plies)
        k[key] = model.new_int_var(0, k_max, f"k[{group},{m.marker_id}]")
        use[key] = model.new_bool_var(f"use[{group},{m.marker_id}]")
        model.add(plies <= rules.max_plies * k[key])
        model.add(plies >= rules.min_plies * k[key])  # no small or empty lays
        model.add(k[key] <= k_max * use[key])
        model.add(use[key] <= k[key])

    for col in order.colours:
        c = col.colour
        bounds = {
            s: qty_bounds(q, order.over_pct, order.under_pct) for s, q in col.size_qty.items()
        }
        # Markers holding only sizes of this colour's order.
        usable = [m for m in markers if all(s in bounds for s in m.ratio)]
        for s, (lo, _) in sorted(bounds.items()):
            if lo > 0 and not any(s in m.ratio for m in usable):
                problems.append(f"{c}: no marker contains size {s}")
        produced: dict[str, list[cp_model.LinearExprT]] = {s: [] for s in bounds}
        fabric: list[cp_model.LinearExprT] = []
        for m in usable:
            key = (c, m.marker_id)
            p_max = min(bounds[s][1] // n for s, n in m.ratio.items())
            if p_max < least:
                continue
            p[key] = model.new_int_var(0, p_max, f"p[{c},{m.marker_id}]")
            p_ub[key] = p_max
            if shared:
                has[key] = model.new_bool_var(f"has[{c},{m.marker_id}]")
                model.add(p[key] <= p_max * has[key])
                model.add(p[key] >= has[key])
            else:
                add_lays(c, m, p[key], p_max)
            for s, n in m.ratio.items():
                produced[s].append(n * p[key])
            fabric.append(ply_len[m.marker_id] * p[key])
            cost_terms.append(ply_len[m.marker_id] * p[key])
            if not shared:
                cost_terms += [
                    rules.lay_setup_cost_mm * k[key],
                    rules.marker_cost_mm * use[key],
                ]
        for s, (lo, hi) in bounds.items():
            if not produced[s]:
                if lo > 0:
                    problems.append(f"{c}: no marker can cut size {s} within tolerance")
                continue
            total = sum(produced[s])
            model.add(total >= lo)
            model.add(total <= hi)
            over = model.new_int_var(0, max(hi - col.size_qty[s], 0), f"over[{c},{s}]")
            model.add(over >= total - col.size_qty[s])
            cost_terms.append(OVERCUT_MM * over)
        if col.available_fabric_mm is not None:
            model.add(sum(fabric) <= col.available_fabric_mm)
        for w in col.width_limits:
            wide = [
                ply_len[m.marker_id] * p[c, m.marker_id]
                for m in usable
                if m.width_mm >= w.min_width_mm and (c, m.marker_id) in p
            ]
            if wide:
                model.add(sum(wide) <= w.available_mm)
        if rules.max_markers_per_colour is not None:
            mine = []
            for key in ((c, m.marker_id) for m in usable):
                if key in has:
                    mine.append(has[key])
                elif key in use:
                    mine.append(use[key])
            model.add(sum(mine) <= rules.max_markers_per_colour)

    if shared:
        for m in markers:
            keys = [key for key in p if key[1] == m.marker_id]
            if keys:
                add_lays("", m, sum(p[key] for key in keys), sum(p_ub[key] for key in keys))
                cost_terms += [
                    rules.lay_setup_cost_mm * k["", m.marker_id],
                    rules.marker_cost_mm * use["", m.marker_id],
                ]
                more = model.new_int_var(0, len(keys), f"changes[{m.marker_id}]")
                model.add(more >= sum(has[key] for key in keys) - k["", m.marker_id])
                changes[m.marker_id] = more
                cost_terms.append(rules.colour_change_cost_mm * more)

    if problems:
        return Result(
            "infeasible", "unknown", "; ".join(problems), [], None, None, time.monotonic() - start
        )

    if hint:
        _add_hint(model, hint, p, p_ub, k, use, has, changes, rules.max_plies)
    model.minimize(sum(cost_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    # A deterministic limit as well, so equal inputs stop at the same point.
    solver.parameters.max_deterministic_time = det_limit or (
        time_limit_s / DET_COST if workers <= 1 else time_limit_s
    )
    solver.parameters.random_seed = seed
    solver.parameters.num_workers = workers
    status = solver.solve(model)
    elapsed = time.monotonic() - start

    if status == cp_model.INFEASIBLE or status == cp_model.MODEL_INVALID:
        return Result(
            "infeasible",
            "unknown",
            _explain_infeasible(order, markers, rules) if explain else "",
            [],
            None,
            None,
            elapsed,
        )
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Result(
            "timeout",
            "unknown",
            f"no plan found within {time_limit_s:g} s",
            [],
            None,
            None,
            elapsed,
        )

    lays: list[LayOut] = []
    unseen = 0
    if shared:
        for m in markers:
            if ("", m.marker_id) in k:
                parts = [(c.colour, solver.value(p[c.colour, m.marker_id])) for c in order.colours
                         if (c.colour, m.marker_id) in p]  # fmt: skip
                lays += _stacks(m.marker_id, parts, solver.value(k["", m.marker_id]), rules)
        # A colour divided over two lays is a change that the model did not see.
        seen = sum(solver.value(v) for v in changes.values())
        unseen = len(lays) - len({x.stack_id for x in lays}) - seen
        lays = _numbered(lays)
    for col in order.colours if not shared else []:
        for m in markers:
            key = (col.colour, m.marker_id)
            if key not in p:
                continue
            plies, nlays = solver.value(p[key]), solver.value(k[key])
            for n in split_plies(plies, nlays) if plies > 0 else []:
                lays.append(
                    LayOut(
                        lay_id=f"L{len(lays) + 1:03d}",
                        colour=col.colour,
                        marker_id=m.marker_id,
                        plies=n,
                    )
                )
    extra = unseen * rules.colour_change_cost_mm
    done = status == cp_model.OPTIMAL and extra <= 0
    return Result(
        status="ok",
        solver_status="optimal" if done else "feasible",
        message=""
        if done
        else "a colour is divided over two lays; plan may not be optimal"
        if status == cp_model.OPTIMAL
        else "time limit reached; plan may not be optimal"
        + (CLOCK if elapsed >= 0.97 * time_limit_s else ""),
        lays=lays,
        objective=solver.objective_value + extra,
        best_bound=solver.best_objective_bound,
        wall_time_s=elapsed,
        det_time=solver.response_proto.deterministic_time,
    )


def _usable(
    col: ColourQty, order: OrderIn, markers: Sequence[MarkerIn], least: int
) -> list[MarkerIn]:
    """Markers that can be cut with at least that many plies for this colour."""
    hi = {s: qty_bounds(q, order.over_pct, order.under_pct)[1] for s, q in col.size_qty.items()}
    return [m for m in markers if all(hi.get(s, 0) >= n * least for s, n in m.ratio.items())]


@dataclass
class _Relaxed:
    """The colour's order with fractional plies."""

    bound: int  # no plan can cost less
    whole: float  # least cost of fabric and shares of lays
    fabric: float  # least fabric
    plies: float  # fewest plies
    basis: list[str]  # markers it uses
    extra: dict[str, float]  # reduced cost of a marker / cost of its ply; 0 is best


def _relax(
    col: ColourQty, order: OrderIn, usable: Sequence[MarkerIn], rules: CutOrderRules
) -> _Relaxed | None:
    """Linear relaxation of one colour. None when it has no solution."""

    def run(cost: dict[str, float]) -> tuple[float, list[str], dict[str, float]] | None:
        lp = pywraplp.Solver.CreateSolver("GLOP")
        x = {m.marker_id: lp.NumVar(0, lp.infinity(), "") for m in usable}
        for s, q in col.size_qty.items():
            row = lp.Constraint(*map(float, qty_bounds(q, order.over_pct, order.under_pct)))
            for m in usable:
                if s in m.ratio:
                    row.SetCoefficient(x[m.marker_id], m.ratio[s])
        if col.available_fabric_mm is not None:
            row = lp.Constraint(0, float(col.available_fabric_mm))
            for m in usable:
                row.SetCoefficient(x[m.marker_id], m.length_mm + rules.end_loss_per_ply_mm)
        for w in col.width_limits:
            row = lp.Constraint(0, float(w.available_mm))
            for m in usable:
                if m.width_mm >= w.min_width_mm:
                    row.SetCoefficient(x[m.marker_id], m.length_mm + rules.end_loss_per_ply_mm)
        for i, v in x.items():
            lp.Objective().SetCoefficient(v, cost[i])
        lp.Objective().SetMinimization()
        if lp.Solve() != pywraplp.Solver.OPTIMAL:
            return None
        return (
            lp.Objective().Value(),
            [i for i, v in x.items() if v.solution_value() > 1e-6],
            {i: v.reduced_cost() for i, v in x.items()},
        )

    fabric = {m.marker_id: float(m.length_mm + rules.end_loss_per_ply_mm) for m in usable}
    ply = {i: f + rules.lay_setup_cost_mm / rules.max_plies for i, f in fabric.items()}
    whole, least_fabric, least_plies = run(ply), run(fabric), run(dict.fromkeys(fabric, 1.0))
    if whole is None or least_fabric is None or least_plies is None:
        return None
    # A plan has a whole number of lays, enough for the fewest plies.
    lays = math.ceil(least_plies[0] / rules.max_plies - 1e-6)
    marker = rules.marker_cost_mm if lays > 0 else 0
    bound = max(whole[0], least_fabric[0] + rules.lay_setup_cost_mm * lays) + marker
    return _Relaxed(
        bound=math.ceil(bound - 1e-3),
        whole=whole[0],
        fabric=least_fabric[0],
        plies=least_plies[0],
        basis=whole[1],
        extra={i: max(rc, 0.0) / ply[i] for i, rc in whole[2].items()},
    )


@dataclass
class _ColourSearch:
    order: OrderIn  # this colour only
    usable: list[MarkerIn]
    relaxed: _Relaxed
    weight: list[float]  # chance of each usable marker to be tried
    cost: float = math.inf
    lays: list[LayOut] = field(default_factory=list)
    hint: list[HintLay] = field(default_factory=list)
    tried: set[tuple[tuple[str, int], ...]] = field(default_factory=set)  # by rebuild


def _weights(col: ColourQty, usable: Sequence[MarkerIn], relaxed: _Relaxed) -> list[float]:
    """Prefer markers that are cheap, hold many garments (so fewer lays),
    and look like the order's size mix (so a few of them can finish it)."""
    total = sum(col.size_qty.values()) or 1
    most = max(sum(m.ratio.values()) for m in usable)
    out = []
    for m in usable:
        n = sum(m.ratio.values())
        off = sum(abs(m.ratio.get(s, 0) / n - q / total) for s, q in col.size_qty.items())
        out.append((n / most) ** 3 * math.exp(-1.5 * off - 20 * relaxed.extra[m.marker_id]) + 1e-9)
    return out


def _lays_cost(
    lays: Sequence[LayOut],
    others: Sequence[LayOut],
    markers: Sequence[MarkerIn],
    rules: CutOrderRules,
) -> float:
    """What lays add to the cost of a plan that also holds others."""
    length = {m.marker_id: m.length_mm for m in markers}
    new = {lay.marker_id for lay in lays} - {lay.marker_id for lay in others}
    return float(
        sum(lay.plies * (length[lay.marker_id] + rules.end_loss_per_ply_mm) for lay in lays)
        + len(lays) * rules.lay_setup_cost_mm
        + len(new) * rules.marker_cost_mm
    )


def _fits_widths(
    col: ColourQty, lays: Sequence[LayOut], markers: Sequence[MarkerIn], rules: CutOrderRules
) -> bool:
    """Whether enough fabric is wide enough for the colour's lays."""
    if not col.width_limits:
        return True
    by_id = {m.marker_id: m for m in markers}
    return all(
        sum(
            lay.plies * (by_id[lay.marker_id].length_mm + rules.end_loss_per_ply_mm)
            for lay in lays
            if by_id[lay.marker_id].width_mm >= w.min_width_mm
        )
        <= w.available_mm
        for w in col.width_limits
    )


def _plan_cost(
    col: ColourQty, lays: Sequence[LayOut], ratios: dict[str, dict[str, int]], lays_cost: float
) -> float:
    """Cost of a colour's whole plan: its lays and the overcut garments."""
    over = 0
    for s, q in col.size_qty.items():
        over += max(sum(ratios[lay.marker_id].get(s, 0) * lay.plies for lay in lays) - q, 0)
    return lays_cost + OVERCUT_MM * over


def _subset_search(
    order: OrderIn,
    markers: Sequence[MarkerIn],
    rules: CutOrderRules,
    time_limit_s: float,
    seed: int,
    workers: int,
    hint: Sequence[HintLay] | None,
) -> Result | None:
    """Plan each colour from small random subsets of its markers.

    Every round solves one colour with the markers of its best plan and
    SUBSET others, so a round never makes the plan worse. After a round
    that finds nothing, rebuild() takes a few lays out and cuts what they
    cut with fewer. Returns None when some colour gets no plan this way; the
    full model then decides whether there is one and explains why not. The
    hint is not where the search starts, because it then stays close to the
    hint; it takes over later if it is still the better plan. Equal inputs
    give equal plans as long as the deterministic limit, not the clock, ends
    the search.
    """
    start = time.monotonic()
    rng = random.Random(seed)
    colours: list[_ColourSearch] = []
    for col in order.colours:
        usable = _usable(col, order, markers, rules.min_plies)
        relaxed = _relax(col, order, usable, rules) if usable else None
        if relaxed is None:
            return None
        one = order.model_copy(update={"colours": [col]})
        c = _ColourSearch(one, usable, relaxed, _weights(col, usable, relaxed))
        c.hint = [h for h in hint or [] if h.colour == col.colour]
        colours.append(c)

    det = 0.0

    def left() -> float:
        return time_limit_s - max(det, time.monotonic() - start)

    def improve(c: _ColourSearch, keep: set[str], known: list[HintLay], limit: float) -> None:
        """Solve colour c with the markers in keep, starting from known."""
        nonlocal det
        r = _solve_model(
            c.order,
            [m for m in c.usable if m.marker_id in keep],
            rules,
            max(time_limit_s - (time.monotonic() - start), 0.05),
            rng.randrange(2**31),
            workers,
            known or None,
            explain=False,
            det_limit=limit,
        )
        # Never nothing, so the search ends even if a round reports no time.
        det += DET_COST * max(r.det_time, 0.01)
        if r.status == "ok" and r.objective is not None and r.objective < c.cost - 0.5:
            c.cost, c.lays = r.objective, r.lays

    def attempt(c: _ColourSearch, limit: float) -> None:
        keep = {lay.marker_id for lay in c.lays}
        if not c.lays:
            keep = set(c.relaxed.basis) | {m.marker_id for m in c.usable if len(m.ratio) == 1}
        # Weighted choice without replacement (Efraimidis and Spirakis).
        ranked = sorted(
            zip(c.usable, c.weight, strict=True),
            key=lambda mw: math.log(1.0 - rng.random()) / mw[1],
            reverse=True,
        )
        keep |= {m.marker_id for m, _ in ranked[:SUBSET]}
        known = [
            HintLay(colour=lay.colour, marker_id=lay.marker_id, plies=lay.plies) for lay in c.lays
        ]
        improve(c, keep, known, limit)

    pairs: dict[str, TwoLays] = {}

    def rebuild(c: _ColourSearch) -> None:
        """Take two to four lays out of the plan and cut what is then
        missing with fewer or cheaper ones: the best two lays, after one
        random lay when two are too few. The rest of the plan stays, so the
        size tolerances decide what the new lays may cut."""
        nonlocal det
        col = c.order.colours[0]
        if col.colour not in pairs:
            pairs[col.colour] = TwoLays(sorted(col.size_qty), c.usable, rules)
        two = pairs[col.colour]
        n = min(rng.choice((2, 3, 3, 4)), len(c.lays))
        out = set(rng.sample(range(len(c.lays)), n))
        gone = [lay for i, lay in enumerate(c.lays) if i in out]
        stay = [lay for i, lay in enumerate(c.lays) if i not in out]
        name = tuple(sorted((lay.marker_id, lay.plies) for lay in gone))
        lo, hi = {}, {}
        for s, q in col.size_qty.items():
            made = sum(two.ratios[lay.marker_id].get(s, 0) * lay.plies for lay in stay)
            low, high = qty_bounds(q, order.over_pct, order.under_pct)
            lo[s], hi[s] = low - made, high - made
        new: list[LayOut] = []
        if n == 4 or name in c.tried or not two.fits(lo):
            m = rng.choices(c.usable, c.weight)[0]
            most = min(min(hi[s] // k for s, k in m.ratio.items()), rules.max_plies)
            det += 1e-4
            if most < rules.min_plies:
                return
            plies = rng.randint(max(rules.min_plies, (most + 1) // 2), most)
            new = [LayOut(lay_id="new", colour=col.colour, marker_id=m.marker_id, plies=plies)]
            for s, k in m.ratio.items():
                lo[s] -= k * plies
                hi[s] -= k * plies
            if not two.fits(lo):
                return
        else:
            c.tried.add(name)
        before = _lays_cost(gone, stay, c.usable, rules)
        first = _lays_cost(new, stay, c.usable, rules)
        found, _ = two.find(lo, hi, {lay.marker_id for lay in stay + new}, before - first)
        det += two.effort()
        if not found:
            return
        lays = stay + new
        lays += [LayOut(lay_id="new", colour=col.colour, marker_id=i, plies=p) for i, p in found]
        cost = _plan_cost(col, lays, two.ratios, _lays_cost(lays, [], c.usable, rules))
        if not _fits_widths(col, lays, c.usable, rules):
            return
        if cost < c.cost - 0.5:
            c.cost, c.lays = cost, lays

    per_round = min(ROUND_S, time_limit_s / 10 / len(colours))
    for c in colours:
        for _ in range(3):
            if math.isinf(c.cost):
                attempt(c, per_round)
        if math.isinf(c.cost) and c.hint:
            improve(c, {h.marker_id for h in c.hint}, c.hint, per_round)
        if math.isinf(c.cost):
            return None
    hinted = False
    while left() > 0.05:
        if not hinted and left() < time_limit_s * (1 - HINT_AFTER):
            hinted = True
            for c in colours:
                if c.hint:
                    improve(c, {h.marker_id for h in c.hint}, c.hint, per_round)
        todo = [c for c in colours if c.cost > c.relaxed.bound]
        if not todo:
            break
        # The colour with the most to gain goes first, but not always.
        c = rng.choices(todo, [x.cost - x.relaxed.bound for x in todo])[0]
        cost = c.cost
        attempt(c, max(min(per_round, left()), 0.01))
        until = det + REBUILD_S
        while c.cost >= cost and len(c.lays) > 1 and det < until and left() > 0:
            rebuild(c)

    lays = [lay for c in colours for lay in c.lays]
    cost = sum(c.cost for c in colours)
    bound = sum(c.relaxed.bound for c in colours)
    done = cost <= bound
    clock = CLOCK if det < time_limit_s - 0.05 else ""
    return Result(
        status="ok",
        solver_status="optimal" if done else "feasible",
        message="" if done else "time limit reached; plan may not be optimal" + clock,
        lays=[
            lay.model_copy(update={"lay_id": f"L{i:03d}"}) for i, lay in enumerate(lays, start=1)
        ],
        objective=cost,
        best_bound=float(bound),
        wall_time_s=time.monotonic() - start,
        det_time=det,
    )


def _own_lays(rules: CutOrderRules) -> CutOrderRules:
    return rules.model_copy(update={"allow_colour_mix_in_lay": False})


def _stacks(
    marker_id: str, parts: Sequence[tuple[str, int]], lays: int, rules: CutOrderRules
) -> list[LayOut]:
    """Divide each colour's plies of one marker over that many lays. Whole
    colours when they fit; otherwise lays of equal height, filled colour by
    colour, so that few colours are divided."""
    todo = sorted(((n, c) for c, n in parts if n > 0), key=lambda x: (-x[0], x[1]))
    bins: list[list[tuple[str, int]]] = []
    for lowest in (True, False):  # into the lowest lay, else the first with room
        bins = [[] for _ in range(lays)]
        high = [0] * lays
        for n, c in todo:
            room = [i for i in range(lays) if high[i] + n <= rules.max_plies]
            if not room:
                break
            i = min(room, key=lambda i: high[i]) if lowest else room[0]
            bins[i].append((c, n))
            high[i] += n
        else:
            if min(high, default=0) >= rules.min_plies:
                todo = []
                break
    if todo:
        bins = []
        for left in split_plies(sum(n for n, _ in todo), lays):
            bins.append([])
            while left > 0:
                n, c = todo.pop(0)
                bins[-1].append((c, min(n, left)))
                if n > left:
                    todo.insert(0, (n - left, c))
                left -= min(n, left)
    return [
        LayOut(lay_id="new", colour=c, marker_id=marker_id, plies=n, stack_id=f"{marker_id}/{i}")
        for i, b in enumerate(bins)
        for c, n in b
    ]


def _numbered(lays: Sequence[LayOut]) -> list[LayOut]:
    """L001, L002 and so on; the colours of stack L002 are L002A, L002B."""
    stacks: dict[str | None, list[LayOut]] = {}
    for lay in lays:
        stacks.setdefault(lay.stack_id, []).append(lay)
    out = []
    for i, group in enumerate(stacks.values(), start=1):
        name = f"L{i:03d}"
        one = len(group) == 1
        for j, lay in enumerate(group):
            part = "" if one else chr(ord("A") + j) if j < 26 else f"-{j + 1}"
            new = {"lay_id": name + part, "stack_id": None if one else name}
            out.append(lay.model_copy(update=new))
    return out


def _shared_search(
    order: OrderIn,
    markers: Sequence[MarkerIn],
    rules: CutOrderRules,
    time_limit_s: float,
    seed: int,
    workers: int,
    hint: Sequence[HintLay] | None,
) -> Result:
    """Plan with several colours in one lay.

    A third of the time goes to a plan with a lay of its own for every
    colour. That is also a valid plan here, so the search starts from it and
    the answer is never worse. Then the colours are planned together: in one
    model, or with many markers in rounds as in _subset_search, in turn with
    SwapMarkers, which looks for a plan with one lay less.
    """
    start = time.monotonic()
    own = solve(order, markers, _own_lays(rules), time_limit_s / 3, seed, workers, hint)
    known = [HintLay(colour=x.colour, marker_id=x.marker_id, plies=x.plies) for x in own.lays]
    known = known or list(hint or [])
    det = own.det_time if own.solver_status != "optimal" else 0.0

    def left() -> float:
        return time_limit_s - max(det, time.monotonic() - start)

    pools = [_usable(c, order, markers, 1) for c in order.colours]
    if all(len(pool) <= BIG_POOL for pool in pools):
        r = _solve_model(order, markers, rules, max(left(), 0.1), seed, workers, known)
        r.wall_time_s = time.monotonic() - start
        return r

    relaxed = []
    weight: dict[str, float] = {}
    keep_first: set[str] = set()
    for col, pool in zip(order.colours, pools, strict=True):
        rel = _relax(col, order, pool, rules) if pool else None
        if rel is None:  # this colour alone cannot be cut; the model says why
            return _solve_model(order, markers, rules, max(left(), 0.1), seed, workers)
        relaxed.append(rel)
        keep_first |= set(rel.basis) | {m.marker_id for m in pool if len(m.ratio) == 1}
        for m, w in zip(pool, _weights(col, pool, rel), strict=True):
            weight[m.marker_id] = weight.get(m.marker_id, 0.0) + w
    all_lays = math.ceil(sum(r.plies for r in relaxed) / rules.max_plies - 1e-6)
    bound = max(
        sum(r.whole for r in relaxed),
        sum(r.fabric for r in relaxed) + rules.lay_setup_cost_mm * all_lays,
    )
    bound = math.ceil(bound - 1e-3) + (rules.marker_cost_mm if all_lays > 0 else 0)

    rng = random.Random(seed)
    usable = [m for m in markers if m.marker_id in weight]
    place = {m.marker_id: i for i, m in enumerate(usable)}
    bounds = [
        {s: qty_bounds(q, order.over_pct, order.under_pct) for s, q in c.size_qty.items()}
        for c in order.colours
    ]
    swap = SwapMarkers(order.colours, bounds, usable, rules, rng)
    per_round = min(SHARED_ROUND_S, time_limit_s / 10)
    best: Result | None = None

    def attempt(keep: set[str], known: list[HintLay]) -> bool:
        """Solve with the markers in keep. True when it gave a better plan."""
        nonlocal best, det
        r = _solve_model(
            order,
            [m for m in usable if m.marker_id in keep],
            rules,
            max(time_limit_s - (time.monotonic() - start), 0.05),
            rng.randrange(2**31),
            workers,
            known or None,
            explain=False,
            det_limit=max(min(per_round, left()), 0.01),
        )
        det += DET_COST * max(r.det_time, 0.01)
        if r.objective is None or (best and r.objective >= (best.objective or 0) - 0.5):
            return False
        best = r
        return True

    def fewer(plan: Result) -> bool:
        """Look for a plan with one lay less, or as many but cheaper."""
        nonlocal det
        stacks = {x.stack_id or x.lay_id: place[x.marker_id] for x in plan.lays}
        chosen = list(stacks.values())
        if len(chosen) > max(all_lays, 1):
            chosen.pop(rng.randrange(len(chosen)))
        cost = rules.lay_setup_cost_mm * len(chosen) + rules.marker_cost_mm
        below = (plan.objective or 0) - cost
        until = det + SWAP_S
        while det < until and left() > 0:
            used = swap.work
            found = swap.search(chosen, min(until - det, left()) / DET_COST, below)
            det += DET_COST * (swap.work - used)
            if found is None:
                return False
            # It fits with fractions of plies; often not with whole ones.
            if attempt({usable[i].marker_id for i in found}, []):
                return True
            chosen = list(found)
            chosen[rng.randrange(len(chosen))] = swap.any()
        return False

    if known:
        attempt({h.marker_id for h in known}, known)
    while best is None or ((best.objective or 0) > bound and left() > 0.05):
        if best is not None and fewer(best):
            continue
        ranked = sorted(
            usable, key=lambda m: math.log(1.0 - rng.random()) / weight[m.marker_id], reverse=True
        )
        keep = {x.marker_id for x in best.lays} if best else set(keep_first)
        start_at = [
            HintLay(colour=x.colour, marker_id=x.marker_id, plies=x.plies)
            for x in (best.lays if best else [])
        ]
        attempt(keep | {m.marker_id for m in ranked[:SUBSET]}, start_at)
        if best is None and left() <= 0.05:
            return _solve_model(order, markers, rules, time_limit_s / 3, seed, workers, hint)
    done = (best.objective or 0) <= bound
    clock = CLOCK if det < time_limit_s - 0.05 else ""
    best.solver_status = "optimal" if done else "feasible"
    best.message = "" if done else "time limit reached; plan may not be optimal" + clock
    best.best_bound = float(bound)
    best.wall_time_s, best.det_time = time.monotonic() - start, det
    return best


def _add_hint(
    model: cp_model.CpModel,
    hint: Sequence[HintLay],
    p: dict[tuple[str, str], cp_model.IntVar],
    p_ub: dict[tuple[str, str], int],
    k: dict[tuple[str, str], cp_model.IntVar],
    use: dict[tuple[str, str], cp_model.IntVar],
    has: dict[tuple[str, str], cp_model.IntVar],
    changes: dict[str, cp_model.IntVar],
    max_plies: int,
) -> None:
    """Start the search from a known plan. Pairs the hint does not mention
    are hinted to zero, so the hint is a complete solution."""
    plies: dict[tuple[str, str], int] = {}
    for h in hint:
        plies[(h.colour, h.marker_id)] = plies.get((h.colour, h.marker_id), 0) + h.plies
    total = dict.fromkeys(k, 0)
    held = dict.fromkeys(changes, 0)  # colours per marker
    for key, var in p.items():
        v = min(plies.get(key, 0), p_ub[key])
        model.add_hint(var, v)
        if key in has:
            model.add_hint(has[key], 1 if v > 0 else 0)
            held[key[1]] += 1 if v > 0 else 0
        total[key if key in k else ("", key[1])] += v
    for key, v in total.items():
        model.add_hint(k[key], math.ceil(v / max_plies))
        model.add_hint(use[key], 1 if v > 0 else 0)
    for i, more in changes.items():
        lays = math.ceil(total["", i] / max_plies)
        model.add_hint(more, max(held[i] - lays, 0))


NO_COMBINATION = "no combination of these markers cuts every size within tolerance"


def _no_combination(
    col: ColourQty, order: OrderIn, markers: Sequence[MarkerIn], time_limit_s: float
) -> str:
    """Name the sizes that cannot be met: find the plies that miss the
    tolerances by the fewest garments. Empty when every size can be met."""
    bounds = {s: qty_bounds(q, order.over_pct, order.under_pct) for s, q in col.size_qty.items()}
    model = cp_model.CpModel()
    produced: dict[str, list[cp_model.LinearExprT]] = {s: [] for s in bounds}
    for m in markers:
        if not all(s in bounds for s in m.ratio):
            continue
        p = model.new_int_var(0, max(bounds[s][1] // n for s, n in m.ratio.items()) + 1, "p")
        for s, n in m.ratio.items():
            produced[s].append(n * p)
    big = 2 * sum(hi for _, hi in bounds.values()) * max(1, len(markers))
    short, over = {}, {}
    for s, (lo, hi) in bounds.items():
        short[s] = model.new_int_var(0, max(lo, 0), "short")
        over[s] = model.new_int_var(0, big, "over")
        model.add(cp_model.LinearExpr.sum(produced[s]) + short[s] >= lo)
        model.add(cp_model.LinearExpr.sum(produced[s]) - over[s] <= hi)
    model.minimize(sum(short.values()) + sum(over.values()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.max_deterministic_time = time_limit_s
    solver.parameters.num_workers = 1
    if solver.solve(model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return ""
    misses = [(solver.value(v), "short", s) for s, v in short.items()]
    misses += [(solver.value(v), "too many", s) for s, v in over.items()]
    misses = sorted((x for x in misses if x[0] > 0), key=lambda x: (-x[0], x[2]))
    if not misses:
        return ""
    named = ", ".join(f"size {s} {n} {what}" for n, what, s in misses[:3])
    if len(misses) > 3:
        named += f" and {len(misses) - 3} more"
    return (
        f"{col.colour}: {NO_COMBINATION}; the closest leaves {named}. "
        f"Add a marker holding only size {misses[0][2]}, or allow more tolerance"
    )


def _short(colour: str, need: float, have: float) -> str:
    return (
        f"{colour}: fabric short by {(need - have) / 1000:.1f} m "
        f"(needs at least {need / 1000:.1f} m, has {have / 1000:.1f} m)"
    )


def _explain_infeasible(order: OrderIn, markers: Sequence[MarkerIn], rules: CutOrderRules) -> str:
    """Say whether fabric is short (and by how much) or quantities cannot
    be met with these markers at all. It takes at most about EXPLAIN_S: the
    caller waits only a while longer than its own time limit."""
    each = EXPLAIN_S / 2 / max(len(order.colours), 1)
    if not any(c.available_fabric_mm is not None or c.width_limits for c in order.colours):
        near = [_no_combination(c, order, markers, 2 * each) for c in order.colours]
        return "; ".join(n for n in near if n) or NO_COMBINATION
    relaxed = order.model_copy(
        update={
            "colours": [
                c.model_copy(update={"available_fabric_mm": None, "width_limits": []})
                for c in order.colours
            ]
        }
    )
    parts = []
    # The relaxation proves most shortages at once; no plan needs less.
    for col, c in zip(relaxed.colours, order.colours, strict=True):
        usable = _usable(col, relaxed, markers, rules.min_plies)
        least = _relax(col, relaxed, usable, rules) if usable else None
        have = c.available_fabric_mm
        if least is not None and have is not None and least.fabric > have:
            parts.append(_short(col.colour, least.fabric, have))
    if parts:
        return "; ".join(parts)
    for col in relaxed.colours:
        single = relaxed.model_copy(update={"colours": [col]})
        r = _solve_model(
            single,
            markers,
            rules.model_copy(update={"lay_setup_cost_mm": 0, "marker_cost_mm": 0}),
            time_limit_s=each,
            seed=0,
        )
        avail = next(c.available_fabric_mm for c in order.colours if c.colour == col.colour)
        if r.status != "ok":
            parts.append(
                _no_combination(col, order, markers, each) or f"{col.colour}: {NO_COMBINATION}"
            )
            continue
        need = sum(
            lay.plies
            * (
                next(m.length_mm for m in markers if m.marker_id == lay.marker_id)
                + rules.end_loss_per_ply_mm
            )
            for lay in r.lays
        )
        if avail is not None and need > avail:
            parts.append(_short(col.colour, need, avail))
        elif next(c.width_limits for c in order.colours if c.colour == col.colour):
            parts.append(
                f"{col.colour}: too few rolls are wide enough for these markers; "
                "add markers that fit the narrow rolls"
            )
    return "; ".join(parts) or "infeasible"
