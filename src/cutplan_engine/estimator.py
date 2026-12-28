"""Marker length estimator (plan D17, A1 v1).

Model: marker *area* is close to linear in the garments it holds, so

    length_mm * width_mm  ~  a + b * h + c * g * (g - 1) + sum_s d_s * n_s

with h = g - 0.01 * g * (g - 1), a prior nesting gain of 1% per extra
garment

where n_s is the count of size s and g the total garments. The g(g-1) term
captures better nesting on markers with more garments. Fitting area (not
length) lets one model serve markers of different widths: the prediction
is divided by the query width.

b is the area of an average garment, a a fixed overhead, c corrects the
prior nesting gain and d_s says how much size s differs from the average.
a, c and d_s have zero-mean Bayesian priors (see fit), so a short history
(even 3 markers) gives usable lengths with wide intervals, while a long
history is barely affected. Reports:
- a 95% prediction interval per query, so the planner knows when an
  estimate is too loose and an exact CAD length is needed;
- leave-one-out mean absolute error in mm, computed exactly from the hat
  matrix (no refitting).

With markers of other styles too (fit_similar), every style has its own
garment area b, and its a, c and d_s are a shared part plus a part of its
own. How large the own part may be, that is how alike the styles are, is
chosen by the evidence of the markers. Styles that turn out alike lend each
other their nesting gain and size steps; styles that do not are ignored.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MODEL_NAME = "ridge-area-v1"
MIN_HISTORY = 3
PRIOR_NESTING = 0.01  # prior: each extra garment on a marker saves 1% area

# Two-sided 95% Student t quantiles; for other dof the next smaller key is
# used, which is conservative.
_T95 = {
    1: 12.71,
    2: 4.30,
    3: 3.18,
    4: 2.78,
    5: 2.57,
    6: 2.45,
    7: 2.36,
    8: 2.31,
    9: 2.26,
    10: 2.23,
    15: 2.13,
    20: 2.09,
    30: 2.04,
    60: 2.00,
    120: 1.98,
}

# Floors for the residual spread, as a fraction of the mean area: an exact
# fit on a handful of markers must not produce a zero-width interval.
_MIN_REL_SIGMA = 0.004
_PRIOR_REL_SIGMA = 0.015  # prior residual spread
PRIOR_DOF = 3.0


def t95(dof: float) -> float:
    for k in sorted(_T95, reverse=True):
        if dof >= k:
            return _T95[k]
    return _T95[1]


class EstimatorError(ValueError):
    """The history cannot support an estimate."""


@dataclass(frozen=True)
class Marker:
    ratio: Mapping[str, int]
    width_mm: int
    length_mm: int


@dataclass(frozen=True)
class Prediction:
    length_mm: int
    lower_mm: int
    upper_mm: int


@dataclass
class Model:
    sizes: list[str]
    coef: NDArray[np.float64]
    a_inv: NDArray[np.float64]
    sigma: float
    t: float
    n_train: int
    mae_mm: float | None
    # fit_similar only: positions of the own part next to the shared one.
    n_columns: int = 0
    scale: float = 1.0  # m^2 of a rough garment; coef is in units of it
    lenders: int = 0  # other styles that helped
    alike: float | None = None  # own part against the shared one; small is alike

    def features(self, ratio: Mapping[str, int]) -> NDArray[np.float64]:
        x = _features(ratio, self.sizes)
        if self.n_columns:
            x = _style_row(x, 0, self.n_columns)
        return x

    def predict(self, ratio: Mapping[str, int], width_mm: int) -> Prediction:
        unknown = set(ratio) - set(self.sizes)
        if unknown:
            raise EstimatorError(f"sizes not in history: {', '.join(sorted(unknown))}")
        x = self.features(ratio)
        area = float(x @ self.coef) * self.scale
        se = self.sigma * self.scale * math.sqrt(1.0 + float(x @ self.a_inv @ x))
        scale = 1e6 / width_mm  # area in m^2 -> length in mm
        length = max(1, round(area * scale))
        lower = max(0, math.floor((area - self.t * se) * scale))
        upper = max(length, math.ceil((area + self.t * se) * scale))
        return Prediction(length_mm=length, lower_mm=min(lower, length), upper_mm=upper)

    def teaches(self, ratios: Sequence[Mapping[str, int]]) -> list[float]:
        """For each ratio, the share by which the usual 95% range over all of
        them would narrow once its exact length is known. The lengths
        themselves do not matter, only which sizes and counts are still
        unknown."""
        x = np.vstack([self.features(r) for r in ratios])
        v = x @ self.a_inv
        unsure = np.einsum("ij,ij->i", v, x)
        spread = x.T @ x / len(x)
        gain = np.einsum("ij,jk,ik->i", v, spread, v) / (1.0 + unsure)
        before = 1.0 + float(np.mean(unsure))
        left = np.maximum(before - gain, 0.0) / before
        return [float(g) for g in 1.0 - np.sqrt(left)]


def _features(ratio: Mapping[str, int], sizes: Sequence[str]) -> NDArray[np.float64]:
    g = sum(ratio.values())
    # h is garments less the prior nesting gain; g(g-1) lets the data
    # correct that gain.
    h = g - PRIOR_NESTING * g * (g - 1)
    return np.array([1.0, h, float(g * (g - 1)), *(float(ratio.get(s, 0)) for s in sizes)])


def fit(history: Sequence[Marker], ridge: float = 1e-6) -> Model:
    if len(history) < MIN_HISTORY:
        raise EstimatorError(
            f"need at least {MIN_HISTORY} past markers to estimate lengths, got {len(history)}"
        )
    sizes = sorted({s for m in history for s in m.ratio})
    x = np.vstack([_features(m.ratio, sizes) for m in history])
    y = np.array([m.length_mm * m.width_mm / 1e6 for m in history])  # m^2
    widths = np.array([m.width_mm for m in history], dtype=float)

    xtx = x.T @ x
    # Bayesian ridge. Only h (the average garment area b) is free. The
    # others have zero-mean priors in units of a rough garment area b0:
    #   overhead a ~ N(0, (0.3 b0)^2)       no fixed overhead
    #   nesting  c ~ N(0, (0.005 b0)^2)     ~1% gain per garment, +-0.5%
    #   size     d ~ N(0, (0.08 b0)^2)      sizes differ by ~8% in area
    # with noise sd sigma0 = 1% of the mean marker area. Penalty = sigma0^2 / tau^2.
    mean_area = float(np.mean(y))
    b0 = float(np.sum(y) / np.sum(x[:, 1]))
    sigma0 = 0.01 * mean_area
    taus = [0.3 * b0, math.inf, 0.005 * b0] + [0.08 * b0] * len(sizes)
    penalty = np.diag([0.0 if math.isinf(t) else (sigma0 / t) ** 2 for t in taus])
    penalty += np.diag(ridge * np.diag(xtx))  # numerical safety only
    a_inv = np.linalg.inv(xtx + penalty)
    coef = a_inv @ x.T @ y

    resid = y - x @ coef
    hat = np.einsum("ij,jk,ik->i", x, a_inv, x)
    dof = len(history) - float(np.sum(hat))
    # Residual spread pooled with a prior spread worth PRIOR_DOF markers,
    # so a tiny history does not give absurd Student t widths.
    dof = max(dof, 0.0)
    prior_sigma = _PRIOR_REL_SIGMA * mean_area
    sigma2 = (float(resid @ resid) + PRIOR_DOF * prior_sigma**2) / (dof + PRIOR_DOF)
    sigma = max(math.sqrt(sigma2), _MIN_REL_SIGMA * mean_area)
    t = t95(dof + PRIOR_DOF)

    # Exact leave-one-out residuals; points that alone determine a
    # coefficient (leverage ~ 1) cannot be held out and are skipped.
    ok = hat < 0.999
    mae: float | None = None
    if np.any(ok):
        loo = resid[ok] / (1.0 - hat[ok])
        mae = float(np.mean(np.abs(loo) * 1e6 / widths[ok]))

    return Model(
        sizes=sizes,
        coef=coef,
        a_inv=a_inv,
        sigma=sigma,
        t=t,
        n_train=len(history),
        mae_mm=mae,
    )


# How different styles may be: the own part's prior spread as a share of the
# shared part's. The evidence picks one.
_ALIKE = (0.1, 0.25, 0.5, 1.0, 2.0)


def _style_row(x: NDArray[np.float64], style: int, n_columns: int) -> NDArray[np.float64]:
    """Lays one marker's features out as [shared][style 0][style 1]..."""
    p = len(x)
    out = np.zeros(n_columns)
    out[:p] = x
    out[1] = 0.0  # the garment area is never shared
    at = p * (style + 1)
    out[at : at + p] = x
    return out


# A style lends only what its own markers agree on: at least this many, and
# a typical leave-one-out error of at most this share of a marker's length.
_MIN_LENDER = 4
_MAX_LENDER_ERROR = 0.05


def consistent(markers: Sequence[Marker]) -> bool:
    """Whether one style's markers follow the model well enough to lend."""
    if len(markers) < _MIN_LENDER:
        return False
    mae = fit(markers).mae_mm
    mean = sum(m.length_mm for m in markers) / len(markers)
    return mae is not None and mae <= _MAX_LENDER_ERROR * mean


def fit_similar(own: Sequence[Marker], similar: Sequence[Sequence[Marker]]) -> Model:
    """Fits the first style with the help of the others that are consistent."""
    groups = [own, *(g for g in similar if consistent(g))]
    if not own:
        raise EstimatorError("need at least 1 past marker of this style to learn from similar ones")
    if len(groups) == 1:
        return fit(own)
    n = sum(len(g) for g in groups)
    if n < MIN_HISTORY:
        raise EstimatorError(
            f"need at least {MIN_HISTORY} past markers to estimate lengths, got {n}"
        )
    sizes = sorted({s for g in groups for m in g for s in m.ratio})
    p = 3 + len(sizes)
    n_columns = p * (len(groups) + 1)
    rows, ys, scales = [], [], []
    for i, g in enumerate(groups):
        x = np.vstack([_features(m.ratio, sizes) for m in g])
        y = np.array([m.length_mm * m.width_mm / 1e6 for m in g])
        scales.append(float(np.sum(y) / np.sum(x[:, 1])))
        rows.append(np.vstack([_style_row(r, i, n_columns) for r in x]))
        ys.append(y / scales[i])  # in garments of its own style
    x_all, y_all = np.vstack(rows), np.concatenate(ys)
    # The garment area is 1 in these units, give or take what a rough
    # average can be off; everything else is in the units of fit().
    y_res = y_all - x_all @ _unit_area(p, len(groups), n_columns)
    mean_size = float(np.mean(y_all))
    sigma0 = 0.01 * mean_size
    shared = np.array([0.3, 1.0, 0.005] + [0.08] * len(sizes))

    best = None
    for alike in _ALIKE:
        # Shared and own parts together vary as much as fit() allows.
        norm = 1 / math.sqrt(1 + alike**2)
        own_tau = shared * alike * norm
        own_tau[1] = 0.5
        tau = np.concatenate([shared * norm, *[own_tau] * len(groups)])
        a = x_all.T @ x_all + np.diag((sigma0 / tau) ** 2)
        a_inv = np.linalg.inv(a)
        coef = a_inv @ x_all.T @ y_res
        resid = y_res - x_all @ coef
        fit_term = float(resid @ resid) + float(np.sum((sigma0 * coef / tau) ** 2))
        logdet = 2 * float(np.sum(np.log(np.diag(np.linalg.cholesky(a))))) + 2 * float(
            np.sum(np.log(tau / sigma0))
        )
        # The noise is unknown: integrated out with the prior spread worth
        # PRIOR_DOF markers.
        prior_ss = PRIOR_DOF * (_PRIOR_REL_SIGMA * mean_size) ** 2
        evidence = -0.5 * logdet - 0.5 * (n + PRIOR_DOF) * math.log(prior_ss + fit_term)
        if best is None or evidence > best[0]:
            best = (evidence, alike, a_inv, coef, resid)
    assert best is not None
    _, alike, a_inv, coef, resid = best

    hat = np.einsum("ij,jk,ik->i", x_all, a_inv, x_all)
    dof = max(n - float(np.sum(hat)), 0.0)
    prior_sigma = _PRIOR_REL_SIGMA * mean_size
    sigma2 = (float(resid @ resid) + PRIOR_DOF * prior_sigma**2) / (dof + PRIOR_DOF)
    k = len(own)
    ok = hat[:k] < 0.999
    # The lenders' tidy markers must not hide that this style's own scatter
    # more: its misses count too, and can only widen the range.
    misses = float(np.sum(resid[:k][ok] ** 2 / (1.0 - hat[:k][ok])))
    own_dof = int(np.sum(ok))
    own_sigma2 = (misses + PRIOR_DOF * sigma2) / (own_dof + PRIOR_DOF)
    if own_sigma2 > sigma2:
        sigma2, dof = own_sigma2, float(own_dof)
    mae: float | None = None
    if k > 1 and np.any(ok):
        widths = np.array([m.width_mm for m in own], dtype=float)
        loo = resid[:k][ok] / (1.0 - hat[:k][ok])
        mae = float(np.mean(np.abs(loo) * scales[0] * 1e6 / widths[ok]))
        mean = sum(m.length_mm for m in own) / k
        if k >= MIN_HISTORY and mae > _MAX_LENDER_ERROR * mean:
            # This style does not behave like a marker model at all; the
            # others would only make its range look surer than it is.
            return fit(own)
    return Model(
        sizes=sizes,
        coef=coef + _unit_area(p, len(groups), n_columns),
        a_inv=a_inv,
        sigma=max(math.sqrt(sigma2), _MIN_REL_SIGMA * mean_size),
        t=t95(dof + PRIOR_DOF),
        n_train=len(own),
        lenders=len(groups) - 1,
        mae_mm=mae,
        n_columns=n_columns,
        scale=scales[0],
        alike=alike,
    )


def _unit_area(p: int, n_groups: int, n_columns: int) -> NDArray[np.float64]:
    out = np.zeros(n_columns)
    for i in range(n_groups):
        out[p * (i + 1) + 1] = 1.0
    return out
