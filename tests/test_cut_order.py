"""CP-SAT cut order tests: golden fixture, brute-force optimality on small
random orders, infeasibility messages, determinism."""

from __future__ import annotations

import itertools
import json
import math
import random

import pytest

from cutplan_engine import cut_order as co
from cutplan_engine.__main__ import run
from cutplan_engine.contracts import ColourQty, CutOrderRules, MarkerIn, OrderIn
from cutplan_engine.two_lays import TwoLays

FIXTURES = __import__("pathlib").Path(__file__).resolve().parents[2] / "contracts" / "fixtures"


def rules(**kw: int) -> CutOrderRules:
    base = dict(
        max_lay_length_mm=12000,
        max_plies=80,
        end_loss_per_ply_mm=30,
        lay_setup_cost_mm=2000,
        marker_cost_mm=1000,
    )
    base.update(kw)
    return CutOrderRules(**base)


def cost(order: OrderIn, markers: list[MarkerIn], r: CutOrderRules, lays: list[co.LayOut]) -> int:
    """Independent cost of a plan (same definition as the model)."""
    by_id = {m.marker_id: m for m in markers}
    total = 0
    used = set()
    for lay in lays:
        total += (
            lay.plies * (by_id[lay.marker_id].length_mm + r.end_loss_per_ply_mm)
            + r.lay_setup_cost_mm
        )
        used.add((lay.colour, lay.marker_id))
    total += r.marker_cost_mm * len(used)
    for col in order.colours:
        for s, q in col.size_qty.items():
            made = sum(
                lay.plies * by_id[lay.marker_id].ratio.get(s, 0)
                for lay in lays
                if lay.colour == col.colour
            )
            lo, hi = co.qty_bounds(q, order.over_pct, order.under_pct)
            assert lo <= made <= hi, (s, made, lo, hi)
            total += co.OVERCUT_MM * max(made - q, 0)
    return total


def brute_force(order: OrderIn, markers: list[MarkerIn], r: CutOrderRules) -> int | None:
    col = order.colours[0]
    bounds = {s: co.qty_bounds(q, order.over_pct, order.under_pct) for s, q in col.size_qty.items()}
    ranges = [range(0, min(bounds[s][1] // n for s, n in m.ratio.items()) + 1) for m in markers]
    best = None
    for plies in itertools.product(*ranges):
        made = {
            s: sum(p * m.ratio.get(s, 0) for p, m in zip(plies, markers, strict=True))
            for s in bounds
        }
        if any(not (bounds[s][0] <= made[s] <= bounds[s][1]) for s in bounds):
            continue
        c = 0
        for p, m in zip(plies, markers, strict=True):
            if p:
                c += (
                    p * (m.length_mm + r.end_loss_per_ply_mm)
                    + r.lay_setup_cost_mm * math.ceil(p / r.max_plies)
                    + r.marker_cost_mm
                )
        c += sum(co.OVERCUT_MM * max(made[s] - col.size_qty[s], 0) for s in bounds)
        best = c if best is None else min(best, c)
    return best


def test_fixture_golden() -> None:
    raw = (FIXTURES / "solve_cut_order" / "basic.request.json").read_text()
    want = json.loads((FIXTURES / "solve_cut_order" / "basic.response.json").read_text())
    got = json.loads(run("solve_cut_order", raw)[0])
    assert got["status"] == "ok"
    assert got["solver"]["status"] == "optimal"
    assert got["solver"]["objective"] == want["solver"]["objective"]
    assert [(lay["marker_id"], lay["plies"]) for lay in got["lays"]] == [
        (lay["marker_id"], lay["plies"]) for lay in want["lays"]
    ]


@pytest.mark.parametrize("seed", range(20))
def test_optimal_matches_brute_force(seed: int) -> None:
    rng = random.Random(seed)
    sizes = ["S", "M", "L"]
    qty = {s: rng.randint(2, 9) for s in sizes}
    order = OrderIn(
        order_id="T",
        colours=[ColourQty(colour="C", size_qty=qty)],
        over_pct=rng.choice([0, 5, 10]),
        under_pct=rng.choice([0, 3]),
    )
    markers = [
        MarkerIn(marker_id=f"S{s}", ratio={s: 1}, length_mm=1000 + 50 * i, width_mm=1780)
        for i, s in enumerate(sizes)
    ]
    for j in range(2):
        ratio = {s: rng.randint(1, 2) for s in rng.sample(sizes, rng.randint(2, 3))}
        g = sum(ratio.values())
        length = round(
            sum(1000 + 50 * sizes.index(s) for s in ratio for _ in range(ratio[s]))
            * (1 - 0.012 * (g - 1))
        )
        markers.append(MarkerIn(marker_id=f"X{j}", ratio=ratio, length_mm=length, width_mm=1780))
    r = rules(max_plies=rng.choice([3, 5, 80]), lay_setup_cost_mm=rng.choice([0, 500, 3000]))
    res = co.solve(order, markers, r, time_limit_s=10, seed=1)
    want = brute_force(order, markers, r)
    assert want is not None
    assert res.status == "ok" and res.solver_status == "optimal"
    assert cost(order, markers, r, res.lays) == want
    assert all(lay.plies <= r.max_plies for lay in res.lays)


def test_split_plies() -> None:
    assert co.split_plies(170, 3) == [57, 57, 56]
    assert co.split_plies(80, 1) == [80]


@pytest.mark.parametrize(
    ("q", "over", "under", "lo", "hi"),
    [
        (100, 3, 0, 100, 103),
        (1000, 3, 2, 980, 1030),
        (100, 5, 0, 100, 105),
        (333, 3, 1, 330, 342),
        (0, 3, 0, 0, 0),
    ],
)
def test_qty_bounds_same_as_go(q: int, over: float, under: float, lo: int, hi: int) -> None:
    assert co.qty_bounds(q, over, under) == (lo, hi)


def small_order(**colour_kw: int) -> tuple[OrderIn, list[MarkerIn]]:
    order = OrderIn(
        order_id="T",
        colours=[ColourQty(colour="NAVY", size_qty={"S": 40, "M": 80}, **colour_kw)],
        over_pct=0,
        under_pct=0,
    )
    markers = [MarkerIn(marker_id="A", ratio={"S": 1, "M": 2}, length_mm=3300, width_mm=1780)]
    return order, markers


def test_fabric_short_message() -> None:
    order, markers = small_order(available_fabric_mm=100_000)
    res = co.solve(order, markers, rules(), time_limit_s=5, seed=1)
    assert res.status == "infeasible"
    assert "short by 33.2 m" in res.message  # needs 40 x 3.33 m = 133.2 m


def test_missing_size_message() -> None:
    order, markers = small_order()
    order = order.model_copy(
        update={"colours": [ColourQty(colour="NAVY", size_qty={"S": 40, "M": 80, "XL": 10})]}
    )
    res = co.solve(order, markers, rules(), time_limit_s=5, seed=1)
    assert res.status == "infeasible"
    assert "XL" in res.message


def test_impossible_tolerance_message() -> None:
    # S:M must be exactly 1:3 with only a 1:2 marker and no tolerance.
    order = OrderIn(
        order_id="T",
        colours=[ColourQty(colour="NAVY", size_qty={"S": 40, "M": 120})],
        over_pct=0,
        under_pct=0,
    )
    markers = [MarkerIn(marker_id="A", ratio={"S": 1, "M": 2}, length_mm=3300, width_mm=1780)]
    res = co.solve(order, markers, rules(), time_limit_s=5, seed=1)
    assert res.status == "infeasible"
    assert "NAVY: no combination" in res.message
    # Nearest: 40 plies (M 40 short), 60 plies (S 20 too many) or between.
    assert "size S" in res.message and "20 too many" in res.message


def test_impossible_tolerance_names_only_the_bad_colour() -> None:
    good = ColourQty(colour="WHITE", size_qty={"S": 50, "M": 100})
    bad = ColourQty(colour="NAVY", size_qty={"S": 50, "M": 101})
    order = OrderIn(order_id="T", colours=[good, bad], over_pct=0, under_pct=0)
    markers = [MarkerIn(marker_id="A", ratio={"S": 1, "M": 2}, length_mm=3300, width_mm=1780)]
    res = co.solve(order, markers, rules(), time_limit_s=5, seed=1)
    assert "WHITE" not in res.message
    assert "size M 1 short" in res.message


def test_deterministic() -> None:
    raw = (FIXTURES / "solve_cut_order" / "basic.request.json").read_text()
    a = json.loads(run("solve_cut_order", raw)[0])
    b = json.loads(run("solve_cut_order", raw)[0])
    a["solver"].pop("wall_time_s")
    b["solver"].pop("wall_time_s")
    assert a == b


def test_hint_is_accepted_and_does_not_change_the_optimum() -> None:
    raw = json.loads((FIXTURES / "solve_cut_order" / "hinted.request.json").read_text())
    got = json.loads(run("solve_cut_order", json.dumps(raw))[0])
    assert got["status"] == "ok" and got["solver"]["status"] == "optimal"
    assert got["solver"]["objective"] == 803000  # same optimum as without the hint


# Subset search (more than BIG_POOL markers)


def big_pool(sizes: list[str], length: dict[str, int], garments: int) -> list[MarkerIn]:
    out = []
    for counts in itertools.product(range(garments + 1), repeat=len(sizes)):
        if 0 < sum(counts) <= garments:
            ratio = {s: n for s, n in zip(sizes, counts, strict=True) if n}
            mm = sum(length[s] * n for s, n in ratio.items())
            out.append(MarkerIn(marker_id=f"M{len(out)}", ratio=ratio, length_mm=mm, width_mm=1500))
    return out


SIZES = ["S", "M", "L", "XL"]
LENGTH = dict(zip(SIZES, [1420, 1441, 1462, 1500], strict=True))


def big_order(qty: list[int], over: float = 0) -> OrderIn:
    size_qty = dict(zip(SIZES, qty, strict=True))
    return OrderIn(
        order_id="BIG",
        colours=[ColourQty(colour="C", size_qty=size_qty)],
        over_pct=over,
        under_pct=0,
    )


def test_subset_search_reaches_the_published_optimum() -> None:
    """Order S4 of Tsao et al.: two lays with no extra garment are enough,
    and any plan needs all the fabric they use."""
    order = big_order([80, 95, 58, 28])
    markers = big_pool(SIZES, LENGTH, 13)
    r = rules(
        max_lay_length_mm=20000,
        max_plies=40,
        end_loss_per_ply_mm=0,
        lay_setup_cost_mm=50000,
        marker_cost_mm=0,
    )
    assert len(markers) > co.BIG_POOL
    res = co.solve(order, markers, r, time_limit_s=6, seed=1)
    assert res.status == "ok" and len(res.lays) == 2
    assert res.objective == cost(order, markers, r, res.lays)
    assert res.best_bound is not None and res.best_bound <= res.objective


def test_shortage_is_said_without_another_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reason used to take a search of 10 s per colour, longer than the
    caller waits, so the planner never saw it."""
    order = big_order([654, 443, 938, 245], over=3)
    short = order.colours[0].model_copy(update={"available_fabric_mm": 3_000_000})
    calls = []
    search = co._solve_model
    monkeypatch.setattr(co, "_solve_model", lambda *a, **k: calls.append(1) or search(*a, **k))
    markers = big_pool(SIZES, LENGTH, 6)
    res = co.solve(order.model_copy(update={"colours": [short]}), markers, rules(), 4, 1)
    assert res.status == "infeasible" and "C: fabric short by" in res.message
    assert len(calls) == 1


def test_subset_search_is_deterministic_and_within_the_bound() -> None:
    order = big_order([654, 443, 938, 245], over=3)
    markers = big_pool(SIZES, LENGTH, 6)
    runs = [co.solve(order, markers, rules(), time_limit_s=4, seed=3) for _ in range(2)]
    a, b = runs
    assert a.lays == b.lays and a.objective == b.objective
    assert a.objective == cost(order, markers, rules(), a.lays)
    assert a.best_bound is not None and a.objective is not None
    assert a.objective * 0.97 <= a.best_bound <= a.objective


def test_subset_search_bound_is_never_above_the_optimum(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(co, "BIG_POOL", 0)
    for seed in range(12):
        rng = random.Random(seed)
        sizes = ["S", "M", "L"]
        order = OrderIn(
            order_id="T",
            colours=[ColourQty(colour="C", size_qty={s: rng.randint(2, 9) for s in sizes})],
            over_pct=rng.choice([0, 10]),
            under_pct=0,
        )
        markers = [
            MarkerIn(marker_id=f"S{s}", ratio={s: 1}, length_mm=1000 + i, width_mm=1)
            for i, s in enumerate(sizes)
        ]
        markers.append(MarkerIn(marker_id="X", ratio={"S": 1, "M": 1}, length_mm=1900, width_mm=1))
        r = rules(max_plies=rng.choice([3, 80]))
        res = co.solve(order, markers, r, time_limit_s=1, seed=seed)
        want = brute_force(order, markers, r)
        assert want is not None and res.best_bound is not None and res.objective is not None
        assert res.best_bound <= want <= res.objective


def test_large_pool_without_a_plan_is_explained() -> None:
    order = big_order([10, 10, 10, 11])
    even = [
        MarkerIn(
            marker_id=m.marker_id,
            ratio={s: 2 * n for s, n in m.ratio.items()},
            length_mm=2 * m.length_mm,
            width_mm=1500,
        )
        for m in big_pool(SIZES, LENGTH, 5)
    ]
    assert len(even) > co.BIG_POOL
    res = co.solve(order, even, rules(max_lay_length_mm=20000), time_limit_s=5, seed=1)
    assert res.status == "infeasible"
    assert "XL" in res.message


@pytest.mark.parametrize("seed", range(10))
def test_two_lays_matches_brute_force(seed: int) -> None:
    rng = random.Random(seed)
    markers = big_pool(["S", "M"], {"S": 1000 + rng.randint(0, 90), "M": 1100}, 3)
    r = rules(max_plies=5, marker_cost_mm=rng.choice([0, 700]))
    a, b = rng.choices(markers, k=2)
    target = {s: a.ratio.get(s, 0) * 4 + b.ratio.get(s, 0) * 3 for s in ("S", "M")}
    known = {markers[0].marker_id}

    def price(lays: list[tuple[MarkerIn, int]]) -> int:
        new = {m.marker_id for m, _ in lays} - known
        fabric = sum(n * (m.length_mm + r.end_loss_per_ply_mm) for m, n in lays)
        return fabric + len(lays) * r.lay_setup_cost_mm + len(new) * r.marker_cost_mm

    one = [(m, n) for m in markers for n in range(1, 6)]
    plans = [[x] for x in one] + [list(x) for x in itertools.combinations(one, 2)]
    plans += [[x, x] for x in one]
    exact = [
        price(p)
        for p in plans
        if all(sum(m.ratio.get(s, 0) * n for m, n in p) == q for s, q in target.items())
    ]
    found, got = TwoLays(["S", "M"], markers, r).find(target, target, known, math.inf)
    assert found and got == min(exact)
    assert TwoLays(["S", "M"], markers, r).find(target, target, known, min(exact))[0] == []


def test_min_plies_is_kept_when_it_can_be() -> None:
    """Hand example: 41 S and 40 M. Exactly 40 plies of S1 M1 and one ply of
    S is cheapest, but a one-ply lay is not worth setting up."""
    markers = [
        MarkerIn(marker_id="SM", ratio={"S": 1, "M": 1}, length_mm=2000, width_mm=1780),
        MarkerIn(marker_id="S", ratio={"S": 1}, length_mm=1100, width_mm=1780),
    ]
    free_lays = {"lay_setup_cost_mm": 0, "marker_cost_mm": 0}

    def small(over: float) -> OrderIn:
        colour = ColourQty(colour="NAVY", size_qty={"S": 41, "M": 40})
        return OrderIn(order_id="O", colours=[colour], over_pct=over, under_pct=0)

    o = small(10)
    free = co.solve(o, markers, rules(**free_lays), 5, 1)
    assert min(lay.plies for lay in free.lays) == 1
    kept = co.solve(o, markers, rules(min_plies=5, **free_lays), 5, 1)
    assert [(lay.marker_id, lay.plies) for lay in kept.lays] == [("SM", 41)]
    none = co.solve(small(0), markers, rules(min_plies=5, **free_lays), 5, 1)
    assert none.status == "infeasible"


def test_two_lays_uses_the_tolerance_and_min_plies() -> None:
    markers = [
        MarkerIn(marker_id="SM", ratio={"S": 1, "M": 1}, length_mm=2000, width_mm=1780),
        MarkerIn(marker_id="S", ratio={"S": 1}, length_mm=1100, width_mm=1780),
    ]
    lo, hi = {"S": 12, "M": 10}, {"S": 13, "M": 12}
    two = TwoLays(["S", "M"], markers, rules(lay_setup_cost_mm=0, marker_cost_mm=0))
    assert sorted(two.find(lo, hi, set(), math.inf)[0]) == [("S", 2), ("SM", 10)]
    two = TwoLays(["S", "M"], markers, rules(min_plies=5, lay_setup_cost_mm=0, marker_cost_mm=0))
    assert two.find(lo, hi, set(), math.inf)[0] == [("SM", 12)]


def shared_cost(
    order: OrderIn, markers: list[MarkerIn], r: CutOrderRules, lays: list[co.LayOut]
) -> int:
    """Independent cost of a plan with shared lays; checks the stacks too."""
    by_id = {m.marker_id: m for m in markers}
    stacks: dict[str, list[co.LayOut]] = {}
    for lay in lays:
        stacks.setdefault(lay.stack_id or lay.lay_id, []).append(lay)
    assert len({lay.lay_id for lay in lays}) == len(lays)
    for parts in stacks.values():
        assert len({lay.marker_id for lay in parts}) == 1
        assert len({lay.colour for lay in parts}) == len(parts)
        assert r.min_plies <= sum(lay.plies for lay in parts) <= r.max_plies
    total = r.lay_setup_cost_mm * len(stacks)
    total += r.colour_change_cost_mm * (len(lays) - len(stacks))
    total += r.marker_cost_mm * len({lay.marker_id for lay in lays})
    for lay in lays:
        total += lay.plies * (by_id[lay.marker_id].length_mm + r.end_loss_per_ply_mm)
    for col in order.colours:
        for s, q in col.size_qty.items():
            mine = [lay for lay in lays if lay.colour == col.colour]
            made = sum(lay.plies * by_id[lay.marker_id].ratio.get(s, 0) for lay in mine)
            lo, hi = co.qty_bounds(q, order.over_pct, order.under_pct)
            assert lo <= made <= hi, (col.colour, s, made, lo, hi)
            total += co.OVERCUT_MM * max(made - q, 0)
    return total


def ways(
    col: ColourQty, order: OrderIn, markers: list[MarkerIn]
) -> list[tuple[tuple[int, ...], int]]:
    """All ply counts per marker that cut the colour, with the overcut."""
    out = []
    for plies in itertools.product(range(12), repeat=3):
        over = 0
        for s, q in col.size_qty.items():
            made = sum(p * m.ratio.get(s, 0) for p, m in zip(plies, markers, strict=True))
            lo, hi = co.qty_bounds(q, order.over_pct, order.under_pct)
            if not lo <= made <= hi:
                break
            over += max(made - q, 0)
        else:
            out.append((plies, over))
    return out


def test_shared_lays_match_brute_force() -> None:
    """Every split of plies over markers for two colours, tried one by one."""
    rng = random.Random(5)
    shared = proven = 0
    for case in range(25):
        sizes = ["S", "M"]
        markers = [
            MarkerIn(marker_id="S1", ratio={"S": 1}, length_mm=rng.randint(900, 1300), width_mm=1),
            MarkerIn(marker_id="M1", ratio={"M": 1}, length_mm=rng.randint(900, 1300), width_mm=1),
            MarkerIn(
                marker_id="SM",
                ratio={"S": rng.randint(1, 2), "M": rng.randint(1, 2)},
                length_mm=rng.randint(1800, 3500),
                width_mm=1,
            ),
        ]
        colours = [
            ColourQty(colour=c, size_qty={s: rng.randint(2, 9) for s in sizes}) for c in "AB"
        ]
        order = OrderIn(order_id="O", colours=colours, over_pct=rng.choice([0, 20]), under_pct=0)
        r = CutOrderRules(
            max_lay_length_mm=12000,
            max_plies=rng.randint(5, 14),
            min_plies=rng.choice([1, 2]),
            end_loss_per_ply_mm=30,
            lay_setup_cost_mm=rng.choice([500, 3000]),
            marker_cost_mm=1000,
            allow_colour_mix_in_lay=True,
            colour_change_cost_mm=rng.choice([0, 400]),
        )

        best = None
        for (pa, oa), (pb, ob) in itertools.product(*(ways(c, order, markers) for c in colours)):
            c = oa + ob
            for a, b, m in zip(pa, pb, markers, strict=True):
                if a + b == 0:
                    continue
                n = math.ceil((a + b) / r.max_plies)
                if n * r.min_plies > a + b:
                    break
                c += (a + b) * (m.length_mm + 30) + n * r.lay_setup_cost_mm + r.marker_cost_mm
                c += r.colour_change_cost_mm * max((a > 0) + (b > 0) - n, 0)
            else:
                best = c if best is None else min(best, c)
        got = co.solve(order, markers, r, 5, 1)
        if best is None:
            assert got.status == "infeasible", case
            continue
        assert shared_cost(order, markers, r, got.lays) == got.objective, case
        # Only a colour divided over two lays may cost more than the best.
        assert got.objective >= best and got.best_bound <= best, case
        proven += got.solver_status == "optimal"
        assert got.solver_status != "optimal" or got.objective == best, case
        shared += any(lay.stack_id for lay in got.lays)
    assert shared > 10 and proven >= 20, (shared, proven)


def test_shared_lays_solve_the_paper_order() -> None:
    """Degraeve and Vandebroek (1995), table 4: a real order in three
    colours. Their plan has 4 lays and 6 garments too many."""
    sizes = ["38", "40", "42", "44", "46"]
    want = {
        "Blue": [54, 84, 91, 60, 29],
        "Red": [30, 61, 89, 76, 45],
        "Green": [25, 70, 63, 54, 39],
    }
    ratios = [c for c in itertools.product(range(5), repeat=5) if 0 < sum(c) <= 4]
    markers = [
        MarkerIn(
            marker_id=f"R{i}",
            ratio={s: n for s, n in zip(sizes, c, strict=True) if n},
            length_mm=1000 * sum(c),
            width_mm=1,
        )
        for i, c in enumerate(ratios)
    ]
    order = OrderIn(
        order_id="O",
        colours=[
            ColourQty(colour=c, size_qty=dict(zip(sizes, q, strict=True))) for c, q in want.items()
        ],
        over_pct=5,
        under_pct=0,
    )
    r = CutOrderRules(
        max_lay_length_mm=8000,
        max_plies=100,
        end_loss_per_ply_mm=0,
        lay_setup_cost_mm=100_000,
        marker_cost_mm=0,
        allow_colour_mix_in_lay=True,
    )
    got = co.solve(order, markers, r, 10, 1)
    assert shared_cost(order, markers, r, got.lays) == got.objective
    assert len({lay.stack_id or lay.lay_id for lay in got.lays}) <= 4


def test_stacks_divide_few_colours() -> None:
    r = CutOrderRules(
        max_lay_length_mm=1, max_plies=50, min_plies=5, end_loss_per_ply_mm=0,
        lay_setup_cost_mm=0, marker_cost_mm=0,
    )  # fmt: skip
    whole = co._stacks("M", [("A", 30), ("B", 40), ("C", 10)], 2, r)
    assert sorted((x.colour, x.plies) for x in whole) == [("A", 30), ("B", 40), ("C", 10)]
    cut = co._stacks("M", [("A", 34), ("B", 34), ("C", 32)], 2, r)
    assert len(cut) == 4 and sum(x.plies for x in cut) == 100
    named = co._numbered(cut)
    assert [x.lay_id for x in named] == ["L001A", "L001B", "L002A", "L002B"]
    alone = co._numbered(co._stacks("M", [("A", 30)], 1, r))
    assert (alone[0].lay_id, alone[0].stack_id) == ("L001", None)


def test_wide_markers_keep_to_wide_rolls() -> None:
    """Shorter wide markers are used only as far as the wide rolls go, with
    few markers and with many."""
    narrow = [m for m in small_pool() if len(m.ratio) > 0]
    wide = [
        m.model_copy(update={"marker_id": "W" + m.marker_id, "length_mm": m.length_mm - 300,
                             "width_mm": 1830})
        for m in narrow
    ]  # fmt: skip
    for pool in (narrow[:6] + wide[:6], narrow + wide):
        col = ColourQty.model_validate(
            {
                "colour": "NAVY",
                "size_qty": {"S": 60, "M": 120},
                "width_limits": [{"min_width_mm": 1830, "available_mm": 60000}],
            }
        )
        order = OrderIn(order_id="O", colours=[col], over_pct=5, under_pct=0)
        r = rules()
        got = co.solve(order, pool, r, 3, 1)
        assert got.status == "ok"
        by_id = {m.marker_id: m for m in pool}
        used = sum(
            lay.plies * (by_id[lay.marker_id].length_mm + r.end_loss_per_ply_mm)
            for lay in got.lays
            if by_id[lay.marker_id].width_mm >= 1830
        )
        assert 0 < used <= 60000


def small_pool() -> list[MarkerIn]:
    """Every ratio of S and M up to 12 garments, singles first."""
    pairs = sorted(
        ((a, b) for a in range(13) for b in range(13) if 0 < a + b <= 12), key=lambda x: sum(x)
    )
    return [
        MarkerIn(
            marker_id=f"N{a}-{b}",
            ratio={s: n for s, n in (("S", a), ("M", b)) if n},
            length_mm=900 * a + 1000 * b + 150,
            width_mm=1780,
        )
        for a, b in pairs
    ]
