"""Cut a set of garments with at most two lays, for less than now.

Used by the subset search for large marker pools. It takes some lays out of
a plan and asks for two that do the same work. Random subsets of markers
rarely hold such a pair, above all when quantities must be met closely. Here
pairs of markers and plies are checked directly: for a first lay (marker a,
p plies) and q plies of the second, the second's ratio is known and only has
to be looked up.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from .contracts import CutOrderRules, MarkerIn

IntArray = npt.NDArray[np.int64]


class TwoLays:
    def __init__(self, sizes: Sequence[str], markers: Sequence[MarkerIn], rules: CutOrderRules):
        self.sizes = list(sizes)
        self.markers = list(markers)
        self.ratios = {m.marker_id: m.ratio for m in markers}
        self.max_plies = rules.max_plies
        self.min_plies = rules.min_plies
        self.lay_cost = rules.lay_setup_cost_mm
        self.marker_cost = rules.marker_cost_mm
        self.ratio: IntArray = np.array(
            [[m.ratio.get(s, 0) for s in self.sizes] for m in markers], dtype=np.int64
        )
        self.ply: IntArray = np.array(
            [m.length_mm + rules.end_loss_per_ply_mm for m in markers], dtype=np.int64
        )
        self.garments: IntArray = self.ratio.sum(axis=1)
        self.most = int(self.garments.max())
        self.per_garment = float((self.ply / self.garments).min())
        # A ratio's key is a weighted sum that may wrap around; every match
        # is checked against the real ratio.
        self.mix: IntArray = np.random.default_rng(0).integers(
            1, 2**40, size=len(self.sizes), dtype=np.int64
        )
        keys = self.ratio @ self.mix
        # Cheapest marker first among equal ratios, so the lookup finds it.
        self.by_key = np.lexsort((self.ply, keys))
        self.keys = keys[self.by_key]

    def fits(self, lo: dict[str, int]) -> bool:
        """Whether two lays can hold the garments still needed."""
        need = sum(max(n, 0) for n in lo.values())
        return 0 < need <= 2 * self.max_plies * self.most

    def effort(self) -> float:
        """Deterministic seconds charged for one find; measured, rounded up."""
        return 0.04 * (self.max_plies / 40) ** 2 * (0.2 + self.ratio.size / 150000)

    def find(
        self,
        lo: dict[str, int],
        hi: dict[str, int],
        known: set[str],
        below: float,
    ) -> tuple[list[tuple[str, int]], float]:
        """The cheapest one or two lays (marker, plies) that cut between lo
        and hi garments of every size and cost less than below; an empty list
        if there are none. Markers in known are in the plan already and cost
        nothing extra.

        For given plies the second lay takes the smallest ratio that reaches
        lo. A bigger ratio within hi is only needed when that marker does not
        exist, and is not looked for.
        """
        low: IntArray = np.array([max(lo.get(s, 0), 0) for s in self.sizes], dtype=np.int64)
        high: IntArray = np.array([hi.get(s, 0) for s in self.sizes], dtype=np.int64)
        extra = np.array([0 if m.marker_id in known else self.marker_cost for m in self.markers])
        best: list[tuple[str, int]] = []

        for p in range(self.max_plies, self.min_plies - 1, -1):
            rows = np.flatnonzero((self.ratio * p <= high).all(axis=1))
            rest = np.maximum(low - self.ratio[rows] * p, 0)
            left = rest.sum(axis=1)
            one = self.ply[rows] * p + extra[rows] + self.lay_cost
            # The second lay has at most p plies, and its fabric costs at
            # least the cheapest garment's share of a marker.
            ok = (left <= p * self.most) & (one + left * self.per_garment < below)
            rows, rest, left, one = rows[ok], rest[ok], left[ok], one[ok]
            if rows.size == 0:
                continue
            whole = left == 0
            if whole.any():
                i = int(np.argmin(np.where(whole, one, np.iinfo(np.int64).max)))
                below, best = float(one[i]), [(self._id(rows[i]), p)]
            room = high - self.ratio[rows] * p
            for q in range(self.min_plies, p + 1):
                ok = (
                    ~whole
                    & (left <= q * self.most)
                    & (one + self.lay_cost + left * self.per_garment < below)
                )
                need = -(-rest[ok] // q)
                fits = (need * q <= room[ok]).all(axis=1)
                if not fits.any():
                    continue
                need = need[fits]
                at_row, at_one = rows[ok][fits], one[ok][fits]
                key = need @ self.mix
                at = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
                second = self.by_key[at]
                hit = (self.keys[at] == key) & (self.ratio[second] == need).all(axis=1)
                if not hit.any():
                    continue
                a, b = at_row[hit], second[hit]
                cost = at_one[hit] + self.ply[b] * q + self.lay_cost + np.where(a == b, 0, extra[b])
                i = int(np.argmin(cost))
                if cost[i] < below:
                    below, best = float(cost[i]), [(self._id(a[i]), p), (self._id(b[i]), q)]
        return best, below

    def _id(self, row: np.int64) -> str:
        return self.markers[int(row)].marker_id
