"""Look for a plan with a given number of lays that several colours share.

The plan is a list of markers, one per lay. A small linear program divides
the plies over the colours and says how far the sizes are from their
tolerances. Then one marker at a time is replaced: the program without it
gives every size a price, and the markers that cut the most expensive sizes
are tried. Plies are fractions here; the caller turns a list that fits into
a real plan with CP-SAT.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ortools.linear_solver import pywraplp

from .contracts import ColourQty, CutOrderRules, MarkerIn

TRY = 6  # markers tried in the place of one
LP_S = 0.0002  # work of one linear program, in deterministic seconds
KICK = 25  # steps without gain before a marker is replaced at random


@dataclass
class _Fit:
    cost: float  # fabric, and the penalty for sizes outside their tolerance
    fits: bool
    gain: np.ndarray  # per marker: what one more ply per colour would save


class SwapMarkers:
    def __init__(
        self,
        colours: Sequence[ColourQty],
        bounds: Sequence[dict[str, tuple[int, int]]],
        markers: Sequence[MarkerIn],
        rules: CutOrderRules,
        rng: random.Random,
    ) -> None:
        self.markers, self.rules, self.rng = markers, rules, rng
        self.work = 0.0  # deterministic seconds used
        self.ply = np.array([m.length_mm + rules.end_loss_per_ply_mm for m in markers], float)
        self.rows = [(c, s, b[s]) for c, b in enumerate(bounds) for s in c_sizes(colours[c])]
        self.count = np.array([[m.ratio.get(s, 0) for m in markers] for _, s, _ in self.rows])
        self.colours = len(colours)
        # A marker may be used for a colour only when it holds no other sizes.
        self.may = np.array(
            [[all(s in b for s in m.ratio) for m in markers] for b in bounds], dtype=bool
        )
        # Garments per ply. Most of a large pool are big markers, but whole
        # plies fit more often with small ones, so each number gets its turn.
        self.garments = np.array([sum(m.ratio.values()) for m in markers], float)
        self.of_size: dict[int, list[int]] = {}
        for i, m in enumerate(markers):
            self.of_size.setdefault(sum(m.ratio.values()), []).append(i)
        # A garment missing costs more than any way to cut it.
        self.miss = 3 * float(max(self.ply))

    def any(self) -> int:
        return self.rng.choice(self.of_size[self.rng.choice(list(self.of_size))])

    def fit(self, chosen: Sequence[int]) -> _Fit:
        self.work += LP_S
        lp = pywraplp.Solver.CreateSolver("GLOP")
        inf = lp.infinity()
        x = [
            [lp.NumVar(0, inf if self.may[c, i] else 0, "") for i in chosen]
            for c in range(self.colours)
        ]
        goal = lp.Objective()
        for j, i in enumerate(chosen):
            height = lp.Constraint(self.rules.min_plies, self.rules.max_plies)
            for c in range(self.colours):
                height.SetCoefficient(x[c][j], 1)
                goal.SetCoefficient(x[c][j], self.ply[i])
        rows, off = [], []
        for r, (c, _, (lo, hi)) in enumerate(self.rows):
            row = lp.Constraint(float(lo), float(hi))
            for j, i in enumerate(chosen):
                if self.count[r, i]:
                    row.SetCoefficient(x[c][j], float(self.count[r, i]))
            for sign in (1, -1):
                v = lp.NumVar(0, inf, "")
                row.SetCoefficient(v, sign)
                goal.SetCoefficient(v, self.miss)
                off.append(v)
            rows.append(row)
        goal.SetMinimization()
        if lp.Solve() != pywraplp.Solver.OPTIMAL:
            return _Fit(float("inf"), False, np.zeros(len(self.markers)))
        price = np.array([row.dual_value() for row in rows])
        gain = np.zeros(len(self.markers))
        for c in range(self.colours):
            mine = [r for r, row in enumerate(self.rows) if row[0] == c]
            saved = price[mine] @ self.count[mine] - self.ply
            gain += np.where(self.may[c], np.maximum(saved, 0), 0)
        return _Fit(goal.Value(), sum(v.solution_value() for v in off) < 1e-6, gain)

    def search(self, chosen: list[int], limit: float, below: float) -> list[int] | None:
        """Swap markers of chosen until every size fits for less than below
        (fabric only), or limit (deterministic seconds) is used up."""
        until = self.work + limit
        now = self.fit(chosen)
        still = 0
        while self.work < until:
            if now.fits and now.cost < below:
                return chosen
            j = self.rng.randrange(len(chosen))
            rest = chosen[:j] + chosen[j + 1 :]
            if still >= KICK:
                chosen, still = [*rest, self.any()], 0
                now = self.fit(chosen)
                continue
            # A little noise, so that the same swap is not tried every time.
            noise = np.array([self.rng.random() for _ in self.markers])
            gain = self.fit(rest).gain * (0.7 + 0.6 * noise) if rest else noise
            gain = gain / self.garments ** self.rng.choice((0.0, 0.5, 1.0))
            best: tuple[float, int, _Fit] | None = None
            for i in np.argsort(-gain, kind="stable")[:TRY]:
                if i == chosen[j]:
                    continue
                f = self.fit([*rest, int(i)])
                if best is None or f.cost < best[0]:
                    best = (f.cost, int(i), f)
            still += 1
            if best is not None and best[0] <= now.cost * 1.002:
                if best[0] < now.cost - 1:
                    still = 0
                chosen, now = [*rest, best[1]], best[2]
        return None


def c_sizes(col: ColourQty) -> list[str]:
    return sorted(col.size_qty)
