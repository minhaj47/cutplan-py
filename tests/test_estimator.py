"""Estimator tests on synthetic markers made like the Go generator:
length = sum(n_s * len_s) * 1780 / width * nesting(g) * noise."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from cutplan_engine import estimator as est
from cutplan_engine.__main__ import run

GARMENT_LEN = {"S": 1040, "M": 1090, "L": 1140, "XL": 1190, "XXL": 1250}


def true_length(ratio: dict[str, int], width: int) -> float:
    g = sum(ratio.values())
    raw = sum(n * GARMENT_LEN[s] for s, n in ratio.items())
    return raw * 1780 / width * max(1 - 0.012 * (g - 1), 0.93)


def random_ratio(
    rng: random.Random, sizes: list[str], max_sizes: int = 4, max_g: int = 6
) -> dict[str, int]:
    k = rng.randint(1, max_sizes)
    picked = rng.sample(sizes, k)
    ratio = {s: 1 for s in picked}
    for _ in range(rng.randint(0, max_g - k)):
        ratio[rng.choice(picked)] += 1
    return ratio


def make_markers(rng: random.Random, n: int, noise: float = 0.005) -> list[est.Marker]:
    out = []
    for _ in range(n):
        r = random_ratio(rng, list(GARMENT_LEN))
        w = rng.choice([1700, 1750, 1780, 1800, 1850])
        length = true_length(r, w) * (1 + rng.uniform(-noise, noise))
        out.append(est.Marker(ratio=r, width_mm=w, length_mm=round(length)))
    return out


def test_accurate_on_synthetic_history() -> None:
    rng = random.Random(7)
    model = est.fit(make_markers(rng, 60))
    assert model.mae_mm is not None
    test = make_markers(random.Random(8), 200, noise=0.0)
    errs = [
        abs(model.predict(m.ratio, m.width_mm).length_mm - m.length_mm) / m.length_mm for m in test
    ]
    assert sum(errs) / len(errs) < 0.01  # mean relative error under 1%
    # LOO error should be in the same range as true held-out error (mm).
    mean_len = sum(m.length_mm for m in test) / len(test)
    assert model.mae_mm < 0.015 * mean_len


def test_interval_coverage() -> None:
    model = est.fit(make_markers(random.Random(1), 80, noise=0.01))
    test = make_markers(random.Random(2), 400, noise=0.01)
    inside = 0
    for m in test:
        p = model.predict(m.ratio, m.width_mm)
        assert p.lower_mm <= p.length_mm <= p.upper_mm
        inside += p.lower_mm <= m.length_mm <= p.upper_mm
    assert inside / len(test) >= 0.85


def test_small_history_gives_wide_but_valid_intervals() -> None:
    hist = make_markers(random.Random(3), 4)
    model = est.fit(hist)
    r = dict(hist[0].ratio)
    p = model.predict(r, 1780)
    assert p.lower_mm <= p.length_mm <= p.upper_mm
    assert p.upper_mm - p.lower_mm > 0


def test_width_scaling() -> None:
    model = est.fit(make_markers(random.Random(4), 50))
    r = {"M": 2, "L": 2}
    narrow = model.predict(r, 1700).length_mm
    wide = model.predict(r, 1850).length_mm
    assert narrow > wide
    assert abs(narrow * 1700 - wide * 1850) / (wide * 1850) < 0.002


def test_too_little_history() -> None:
    with pytest.raises(est.EstimatorError, match="at least 3"):
        est.fit(make_markers(random.Random(5), 2))


def test_unseen_size_rejected() -> None:
    model = est.fit([m for m in make_markers(random.Random(6), 40) if "XXL" not in m.ratio])
    with pytest.raises(est.EstimatorError, match="XXL"):
        model.predict({"XXL": 1}, 1780)


def test_command_skips_unseen_sizes_and_is_deterministic() -> None:
    hist = [m for m in make_markers(random.Random(9), 30) if "XXL" not in m.ratio]
    req = {
        "contract_version": "1",
        "request_id": "r1",
        "history": [
            {"ratio": dict(m.ratio), "width_mm": m.width_mm, "length_mm": m.length_mm} for m in hist
        ],
        "queries": [
            {"query_id": "a", "ratio": {"S": 1, "M": 2}, "width_mm": 1780},
            {"query_id": "b", "ratio": {"XXL": 2}, "width_mm": 1780},
        ],
    }
    out1, _ = run("estimate_markers", json.dumps(req))
    out2, _ = run("estimate_markers", json.dumps(req))
    assert out1 == out2
    data = json.loads(out1)
    assert data["status"] == "ok"
    assert [e["query_id"] for e in data["estimates"]] == ["a"]
    assert "XXL" in data["message"]
    assert data["model"]["n_train"] == len(hist)


def test_command_with_no_history_is_error() -> None:
    req = {
        "contract_version": "1",
        "request_id": "r",
        "history": [],
        "queries": [{"query_id": "a", "ratio": {"S": 1}, "width_mm": 1780}],
    }
    data = json.loads(run("estimate_markers", json.dumps(req))[0])
    assert data["status"] == "error"
    assert "at least 3" in data["message"]


@pytest.mark.parametrize(
    ("n", "max_err", "max_width"), [(3, 0.06, 0.6), (8, 0.02, 0.25), (30, 0.005, 0.05)]
)
def test_quality_by_history_size(n: int, max_err: float, max_width: float) -> None:
    """Point error and interval width shrink as history grows; the interval
    keeps covering the true length."""
    errs, widths, inside, total = [], [], 0, 0
    for seed in range(20):
        model = est.fit(make_markers(random.Random(seed), n))
        for m in make_markers(random.Random(500 + seed), 30, noise=0.0):
            if set(m.ratio) - set(model.sizes):
                continue
            p = model.predict(m.ratio, m.width_mm)
            errs.append(abs(p.length_mm - m.length_mm) / m.length_mm)
            widths.append((p.upper_mm - p.lower_mm) / p.length_mm)
            inside += p.lower_mm <= m.length_mm <= p.upper_mm
            total += 1
    assert sum(errs) / len(errs) < max_err
    assert sorted(widths)[len(widths) // 2] < max_width
    assert inside / total >= 0.9


# --- similar styles ----------------------------------------------------------

SIZES = list(GARMENT_LEN)


def make_style(rng: random.Random, n: int, noise: float = 0.005) -> tuple[list[est.Marker], object]:
    """A style with its own garment size, size steps, nesting and overhead."""
    scale, step = rng.uniform(0.7, 2.2), rng.gauss(0.045, 0.015)
    size = {s: 1 + step * (i - 2) + rng.gauss(0, 0.008) for i, s in enumerate(SIZES)}
    nest, over = rng.gauss(0.012, 0.004), max(0.0, rng.gauss(0.05, 0.05))

    def more(k: int) -> list[est.Marker]:
        out = []
        for _ in range(k):
            r = random_ratio(rng, SIZES)
            w = rng.choice([1700, 1780, 1850])
            g = sum(r.values())
            body = sum(c * size[s] for s, c in r.items()) * max(1 - nest * (g - 1), 0.9)
            area = scale * (over + body) * (1 + rng.gauss(0, noise))
            out.append(est.Marker(ratio=r, width_mm=w, length_mm=round(area * 1e6 / w)))
        return out

    return more(n), more


def _errors(model: est.Model, test: list[est.Marker]) -> tuple[list[float], int]:
    errs, inside = [], 0
    for m in test:
        if set(m.ratio) - set(model.sizes):
            continue
        p = model.predict(m.ratio, m.width_mm)
        errs.append(abs(p.length_mm / m.length_mm - 1))
        inside += p.lower_mm <= m.length_mm <= p.upper_mm
    return errs, inside


@pytest.mark.parametrize(("own_n", "max_err"), [(1, 0.025), (3, 0.02), (5, 0.015)])
def test_similar_styles_help_a_new_style(own_n: int, max_err: float) -> None:
    errs, pooled, inside = [], [], 0
    for seed in range(30):
        rng = random.Random(seed)
        own, more = make_style(rng, own_n)
        others = [make_style(rng, rng.randint(4, 12))[0] for _ in range(5)]
        test = more(20)  # type: ignore[operator]
        e, i = _errors(est.fit_similar(own, others), test)
        errs += e
        inside += i
        pooled += _errors(est.fit([*own, *(m for g in others for m in g)]), test)[0]
    mean = sum(errs) / len(errs)
    assert mean < max_err
    assert inside / len(errs) >= 0.9
    assert mean < 0.25 * sum(pooled) / len(pooled)  # styles mixed as one are far off


def test_styles_that_do_not_fit_do_not_lend() -> None:
    rng = random.Random(3)
    own, _ = make_style(rng, 6)
    bad = [
        est.Marker(m.ratio, m.width_mm, round(m.length_mm * rng.uniform(0.6, 1.6)))
        for m in make_style(rng, 12)[0]
    ]
    few = make_style(rng, 3)[0]
    assert not est.consistent(bad)
    model = est.fit_similar(own, [bad, few])
    alone = est.fit(own)
    assert model.lenders == 0
    q = {"M": 1, "L": 1}
    if not set(q) - set(alone.sizes):
        assert model.predict(q, 1780) == alone.predict(q, 1780)


def test_similar_needs_one_own_marker() -> None:
    others = [make_style(random.Random(i), 8)[0] for i in range(2)]
    with pytest.raises(est.EstimatorError, match="at least 1"):
        est.fit_similar([], others)


def test_command_with_similar_styles() -> None:
    rng = random.Random(11)
    own, _ = make_style(rng, 2)
    others = [make_style(rng, 8)[0] for _ in range(2)]

    def js(ms: list[est.Marker]) -> list[dict[str, object]]:
        return [
            {"ratio": dict(m.ratio), "width_mm": m.width_mm, "length_mm": m.length_mm} for m in ms
        ]

    req = {
        "contract_version": "1",
        "request_id": "r",
        "history": js(own),
        "similar": [{"markers": js(g)} for g in others],
        "queries": [{"query_id": "a", "ratio": {"M": 2, "L": 1}, "width_mm": 1780}],
    }
    data = json.loads(run("estimate_markers", json.dumps(req))[0])
    assert data["status"] == "ok"
    assert data["model"]["n_train"] == 2
    assert data["model"]["similar_styles"] == 2


def test_teaches_is_the_real_narrowing() -> None:
    """The promised gain equals what the ranges do when the marker is added,
    apart from the noise estimate, which is held fixed here."""
    own = make_markers(random.Random(21), 6)
    model = est.fit(own)
    ratios = [
        m.ratio for m in make_markers(random.Random(22), 60) if not set(m.ratio) - set(model.sizes)
    ]
    gain = model.teaches(ratios)
    assert all(0 <= g <= 1 for g in gain)

    def mean_var(a_inv: np.ndarray) -> float:
        x = np.vstack([model.features(r) for r in ratios])
        return 1.0 + float(np.mean(np.einsum("ij,jk,ik->i", x, a_inv, x)))

    for i in (0, 7, 23):
        x = model.features(ratios[i])
        added = np.linalg.inv(np.linalg.inv(model.a_inv) + np.outer(x, x))
        want = 1 - (mean_var(added) / mean_var(model.a_inv)) ** 0.5
        assert gain[i] == pytest.approx(want, rel=1e-6)


def test_markers_that_teach_beat_random_ones() -> None:
    """Three markers asked for what they teach leave a smaller error than
    three random ones."""
    pool = [m.ratio for m in make_markers(random.Random(99), 120)]
    left = {"teach": 0.0, "random": 0.0}
    for seed in range(25):
        for how in left:
            rng = random.Random(seed)
            own, more = make_style(rng, 5)
            by_ratio = {json.dumps(m.ratio, sort_keys=True): m for m in more(400)}  # type: ignore[operator]
            for _ in range(3):
                model = est.fit(own)
                ask = [
                    r
                    for r in pool
                    if not set(r) - set(model.sizes) and json.dumps(r, sort_keys=True) in by_ratio
                ]
                gains = model.teaches(ask)
                i = gains.index(max(gains)) if how == "teach" else rng.randrange(len(ask))
                own.append(by_ratio[json.dumps(ask[i], sort_keys=True)])
            errs, _ = _errors(est.fit(own), list(by_ratio.values()))
            left[how] += sum(errs) / len(errs)
    assert left["teach"] < 0.85 * left["random"]


def test_tidy_lenders_do_not_hide_own_scatter() -> None:
    """A style whose markers scatter by 1% must still get honest ranges when
    its lenders scatter by 0.3%."""
    inside, total = 0, 0
    for seed in range(40):
        rng = random.Random(seed)
        own, more = make_style(rng, 6, noise=0.01)
        others = [make_style(rng, 10, noise=0.003)[0] for _ in range(4)]
        errs, i = _errors(est.fit_similar(own, others), more(20))  # type: ignore[operator]
        inside += i
        total += len(errs)
    assert inside / total >= 0.9
