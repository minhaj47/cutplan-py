"""CP-SAT roll allocation: independent feasibility check, brute-force
optimality on tiny cases, rules (shade, width, split limit), messages,
determinism, and a size like a real order."""

from __future__ import annotations

import itertools
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import pytest

from cutplan_engine import roll_alloc as ra
from cutplan_engine.__main__ import run
from cutplan_engine.contracts import AllocateRules, Allocation, LayIn, RollIn

FIXTURES = Path(__file__).resolve().parents[2] / "contracts" / "fixtures"
RULES = AllocateRules(
    max_lays_per_roll=2, allow_shade_mix_in_lay=False, min_reusable_remnant_mm=1500
)


def check(
    lays: list[LayIn], rolls: list[RollIn], rules: AllocateRules, allocs: list[Allocation]
) -> int:
    """Raise on any broken rule; return the objective computed independently."""
    lay = {x.lay_id: x for x in lays}
    roll = {r.roll_id: r for r in rolls}
    plies: dict[str, int] = defaultdict(int)
    used: dict[str, int] = defaultdict(int)
    lays_of: dict[str, set[str]] = defaultdict(set)
    lots_of: dict[str, set[str]] = defaultdict(set)
    for a in allocs:
        lo, r = lay[a.lay_id], roll[a.roll_id]
        assert r.colour == lo.colour and r.usable_width_mm >= lo.width_mm
        plies[a.lay_id] += a.plies
        used[a.roll_id] += a.plies * lo.ply_length_mm
        lays_of[a.roll_id].add(a.lay_id)
        lots_of[a.lay_id].add(r.shade_lot)
    for x in lays:
        assert plies[x.lay_id] == x.plies, x.lay_id
        if not rules.allow_shade_mix_in_lay:
            assert len(lots_of[x.lay_id]) == 1
    cost = 0
    for rid, u in used.items():
        assert u <= roll[rid].length_mm
        assert len(lays_of[rid]) <= rules.max_lays_per_roll
        rem = roll[rid].length_mm - u
        cost += (ra.REUSE_W if rem >= rules.min_reusable_remnant_mm else ra.WASTE_W) * rem
        cost += ra.ROLL_OPEN_MM + ra.ROLL_LAY_MM * len(lays_of[rid])
    return cost


def brute_force(lays: list[LayIn], rolls: list[RollIn], rules: AllocateRules) -> int | None:
    """Every split of every lay over every roll (tiny cases only)."""
    pairs = [(r, x) for r in rolls for x in lays if ra._eligible(x, r)]
    ranges = [range(0, min(x.plies, r.length_mm // x.ply_length_mm) + 1) for r, x in pairs]
    best = None
    for combo in itertools.product(*ranges):
        allocs = [
            Allocation(lay_id=x.lay_id, roll_id=r.roll_id, plies=p)
            for (r, x), p in zip(pairs, combo, strict=True)
            if p
        ]
        try:
            c = check(lays, rolls, rules, allocs)
        except AssertionError:
            continue
        best = c if best is None else min(best, c)
    return best


def test_fixture() -> None:
    raw = (FIXTURES / "allocate_rolls" / "basic.request.json").read_text()
    req = json.loads(raw)
    out = json.loads(run("allocate_rolls", raw)[0])
    assert out["status"] == "ok" and out["solver"]["status"] == "optimal"
    lays = [LayIn(**x) for x in req["lays"]]
    rolls = [RollIn(**r) for r in req["rolls"]]
    allocs = [Allocation(**a) for a in out["allocations"]]
    assert check(lays, rolls, RULES, allocs) == out["solver"]["objective"]


@pytest.mark.parametrize("seed", range(15))
def test_optimal_matches_brute_force(seed: int) -> None:
    rng = random.Random(seed)
    lays = [
        LayIn(
            lay_id=f"L{i}",
            colour="C",
            marker_id="M",
            plies=rng.randint(2, 4),
            ply_length_mm=rng.choice([3000, 4500]),
            width_mm=1780,
        )
        for i in range(2)
    ]
    rolls = [
        RollIn(
            roll_id=f"R{i}",
            colour="C",
            shade_lot=rng.choice("AB"),
            length_mm=rng.randint(6000, 16000),
            usable_width_mm=rng.choice([1770, 1800, 1800]),
        )
        for i in range(4)
    ]
    rules = AllocateRules(
        max_lays_per_roll=rng.choice([1, 2]),
        allow_shade_mix_in_lay=rng.random() < 0.5,
        min_reusable_remnant_mm=1500,
    )
    want = brute_force(lays, rolls, rules)
    res = ra.solve(lays, rolls, rules, time_limit_s=10, seed=1)
    if want is None:
        assert res.status == "infeasible"
        return
    assert res.status == "ok" and res.solver_status == "optimal", res.message
    assert check(lays, rolls, rules, res.allocations) == want == res.objective


def test_precheck_messages() -> None:
    lay = LayIn(
        lay_id="L1", colour="NAVY", marker_id="M", plies=10, ply_length_mm=5000, width_mm=1780
    )
    narrow = [
        RollIn(roll_id="R1", colour="NAVY", shade_lot="A", length_mm=90000, usable_width_mm=1700)
    ]
    assert "178 cm wide" in ra.solve([lay], narrow, RULES, 5, 1).message
    two_lots = [
        RollIn(
            roll_id=f"R{i}",
            colour="NAVY",
            shade_lot="AB"[i % 2],
            length_mm=30000,
            usable_width_mm=1800,
        )
        for i in range(2)
    ]
    r = ra.solve([lay], two_lots, RULES, 5, 1)
    assert r.status == "infeasible" and "no single shade lot gives 10 plies (best 6)" in r.message


def test_impossible_order_is_said_not_crashed() -> None:
    """Only lot A can carry a lay of 79 plies, and only one of the two. The
    greedy start is then not complete, and OR-Tools 9.15 aborted the whole
    process on this very case (from a made-up order) when given it."""
    lays = [
        LayIn(lay_id=f"L{n}", colour="NAVY", marker_id="M", plies=79, ply_length_mm=n, width_mm=1)
        for n in (6301, 6445)
    ]
    a = [82802, 73915, 75657, 90779, 92922, 77432, 75488, 75174, 89217]
    b = [82701, 79584, 79625, 79184]
    rolls = [
        RollIn(roll_id=f"{lot}{i}", colour="NAVY", shade_lot=lot, length_mm=mm, usable_width_mm=1)
        for lot, lengths in (("A", a), ("B", b))
        for i, mm in enumerate(lengths)
    ]
    r = ra.solve(lays, rolls, RULES, 2, 1)
    assert r.status == "infeasible" and "NAVY" in r.message


def test_shade_mix_allowed_is_feasible() -> None:
    lay = LayIn(
        lay_id="L1", colour="NAVY", marker_id="M", plies=10, ply_length_mm=5000, width_mm=1780
    )
    rolls = [
        RollIn(
            roll_id=f"R{i}",
            colour="NAVY",
            shade_lot="AB"[i % 2],
            length_mm=30000,
            usable_width_mm=1800,
        )
        for i in range(2)
    ]
    r = ra.solve([lay], rolls, RULES.model_copy(update={"allow_shade_mix_in_lay": True}), 5, 1)
    assert r.status == "ok"
    check([lay], rolls, RULES.model_copy(update={"allow_shade_mix_in_lay": True}), r.allocations)


def big_case(seed: int, n_rolls: int = 1200, n_lays: int = 64) -> tuple[list[LayIn], list[RollIn]]:
    """About 300 rolls and 64 lays in 3 colours, 8% more fabric than needed."""
    rng = random.Random(seed)
    colours = ["NAVY", "BLACK", "WHITE"]
    rolls = [
        RollIn(
            roll_id=f"R{i:03d}",
            colour=colours[i % 3],
            shade_lot=rng.choice("AB"),
            length_mm=round(rng.gauss(82000, 6000)),
            usable_width_mm=rng.choice([1790, 1800, 1810]),
        )
        for i in range(n_rolls)
    ]
    lays = []
    for i in range(n_lays):
        c = colours[i % 3]
        lays.append(
            LayIn(
                lay_id=f"L{i:02d}",
                colour=c,
                marker_id="M",
                plies=rng.randint(30, 80),
                ply_length_mm=rng.randint(4000, 9000),
                width_mm=1780,
            )
        )
    # Keep fabric about 8% above need per colour, as orders usually are.
    for c in colours:
        need = sum(x.plies * x.ply_length_mm for x in lays if x.colour == c)
        mine = [r for r in rolls if r.colour == c]
        keep, tot = [], 0
        for r in mine:
            if tot < need * 1.08:
                keep.append(r)
                tot += r.length_mm
        rolls = [r for r in rolls if r.colour != c] + keep
    return lays, rolls


@pytest.mark.slow
@pytest.mark.parametrize("mix", [True, False])
def test_300_rolls_within_60s(mix: bool) -> None:
    lays, rolls = big_case(1)
    assert 280 <= len(rolls) <= 320
    rules = RULES.model_copy(update={"allow_shade_mix_in_lay": mix})
    t = time.monotonic()
    r = ra.solve(lays, rolls, rules, time_limit_s=45, seed=1)
    assert time.monotonic() - t < 60
    assert r.status == "ok", r.message
    check(lays, rolls, rules, r.allocations)


def test_deterministic() -> None:
    lays, rolls = big_case(2, n_rolls=300, n_lays=12)
    rules = RULES.model_copy(update={"allow_shade_mix_in_lay": True})
    a = ra.solve(lays, rolls, rules, time_limit_s=3, seed=5)
    b = ra.solve(lays, rolls, rules, time_limit_s=3, seed=5)
    assert a.allocations == b.allocations


def test_leftovers_are_used_first_when_they_fill_the_lay() -> None:
    lays = [LayIn(lay_id="L1", colour="N", marker_id="M", plies=10, ply_length_mm=5000,
                  width_mm=1700)]  # fmt: skip

    def roll(i: str, lot: str, length: int, leftover: bool = False) -> RollIn:
        return RollIn(roll_id=i, colour="N", shade_lot=lot, length_mm=length,
                      usable_width_mm=1750, leftover=leftover)  # fmt: skip

    new = roll("new", "A", 50000)
    old = [roll("o1", "P/A", 40000, True), roll("o2", "P/A", 40000, True)]
    rules = AllocateRules(
        max_lays_per_roll=2, allow_shade_mix_in_lay=False, min_reusable_remnant_mm=1500
    )
    got = ra.solve(lays, [new, *old], rules, 2, 1)
    assert {a.roll_id for a in got.allocations} == {"o1", "o2"}
    # Too little of the old lot: the new roll cuts the lay alone.
    got = ra.solve(lays, [new, old[0]], rules, 2, 1)
    assert {a.roll_id for a in got.allocations} == {"new"}
