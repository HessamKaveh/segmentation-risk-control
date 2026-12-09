import json

import numpy as np
import pytest

from riskmask import ObjectStats, RiskControl, object_stats
from riskmask.stats import EDGES


def records(n_img=600, seed=0):
    """Synthetic images whose confidence decides how hard their objects are (as under camera degradation)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_img):
        conf = rng.uniform(0.3, 1.0)
        for c in rng.choice(np.arange(1, 21), rng.integers(1, 3), replace=False):
            a = 0.3 + 6 * conf ** 2                         # low confidence -> low class probabilities
            p = rng.beta(a, 1.0, rng.integers(60, 300))
            bnd = np.zeros(len(p), bool); bnd[: len(p) // 4] = True
            soft = len(p) * rng.uniform(0.5, 1.5)
            out.append({"img": i, "cls": int(c), "n_gt": len(p), "n_boundary": int(bnd.sum()),
                        "h_int": np.histogram(p[~bnd], EDGES)[0], "h_bnd": np.histogram(p[bnd], EDGES)[0],
                        "h_neg": np.histogram(rng.beta(1.0, 10.0, 400), EDGES)[0], "argmax_hit": int((p > .5).sum()),
                        "n_pix": 10000, "soft_area": soft / 10000, "pred_area": soft / 10000, "img_conf": conf,
                        "img_sharp": np.nan, "img_bright": np.nan})
    return out


@pytest.fixture(scope="module")
def stats():
    return ObjectStats(records())


def halves(S, seed):
    imgs = np.unique(S.img)
    cal = np.isin(S.img, np.random.default_rng(seed).permutation(imgs)[: len(imgs) // 2])
    return np.where(cal)[0], np.where(~cal)[0]


def test_object_stats_from_probs():
    rng = np.random.default_rng(0)
    lab = np.zeros((40, 50), np.int64); lab[5:25, 10:30] = 7; lab[30:38, 40:48] = 15; lab[0, :] = 255
    probs = rng.dirichlet(np.ones(21), (40, 50)).transpose(2, 0, 1)
    recs = object_stats(probs, lab, img_id=3)
    assert [r["cls"] for r in recs] == [7, 15]
    r = recs[0]
    assert r["n_gt"] == 400 and r["h_int"].sum() + r["h_bnd"].sum() == 400
    assert r["h_neg"].sum() == (lab != 255).sum() - 400
    assert r["soft_area"] == pytest.approx(probs[7].sum() / 2000)
    assert r["img_conf"] == pytest.approx(probs.max(0).mean())
    S = ObjectStats(recs)
    assert np.all(np.diff(S.fnr, axis=1) >= 0) and np.all(S.fnr[:, 0] == 0) and np.allclose(S.fnr[:, -1], 1)


def test_subset_and_concat(stats):
    a, b = stats.subset(np.arange(10)), stats.subset(np.arange(10, 25))
    c = ObjectStats.concat([a, b])
    assert len(c) == 25 and np.array_equal(c.fnr, stats.fnr[:25])
    assert np.array_equal(c.features["img_conf"], stats.features["img_conf"][:25])


@pytest.mark.parametrize("by", [None, "class", "size", "confidence", "confidence+size"])
def test_mean_guarantee(stats, by):
    risks = []
    for r in range(20):
        ci, ti = halves(stats, r)
        rc = RiskControl(0.1, by=by).fit(stats.subset(ci))
        k = rc.group_k({f: v[ti] for f, v in stats.features.items()}, stats.cls[ti])
        risks.append(stats.fnr[ti, k].mean())
    assert np.mean(risks) <= 0.1 + 0.01


def test_confidence_bins_protect_low_confidence_images(stats):
    """One threshold over-protects confident images and under-protects the rest; Mondrian bins fix that."""
    low_single, low_bins = [], []
    for r in range(20):
        ci, ti = halves(stats, r)
        low = stats.features["img_conf"][ti] < 0.45
        for by, acc in [(None, low_single), ("confidence", low_bins)]:
            rc = RiskControl(0.1, by=by, n_bins=4).fit(stats.subset(ci))
            k = rc.group_k({f: v[ti] for f, v in stats.features.items()}, stats.cls[ti])
            acc.append(stats.fnr[ti[low], k[low]].mean())
    assert np.mean(low_single) > 0.15 and np.mean(low_bins) <= 0.13


def test_per_object_guarantee(stats):
    cov = []
    for r in range(20):
        ci, ti = halves(stats, r)
        rc = RiskControl(0.1, guarantee="per-object", beta=0.1).fit(stats.subset(ci))
        k = rc.group_k({f: v[ti] for f, v in stats.features.items()}, stats.cls[ti])
        cov.append((stats.fnr[ti, k] <= 0.1).mean())
    assert np.mean(cov) >= 0.9 - 0.01


def test_abstain_and_roundtrip(stats, tmp_path):
    rc = RiskControl(0.1, by="confidence", max_area=1.0).fit(stats)
    k = rc.group_k(stats.features, stats.cls)
    assert (k == -1).any() and (k >= 0).any()
    assert stats.features["img_conf"][k == -1].mean() < stats.features["img_conf"][k >= 0].mean()
    f = tmp_path / "cal.json"
    rc.save(f)
    json.load(open(f))
    rc2 = RiskControl.load(f)
    assert np.array_equal(rc2.group_k(stats.features, stats.cls), k)


def test_mask_from_probs(stats):
    rc = RiskControl(0.1).fit(stats)
    probs = np.random.default_rng(1).dirichlet(np.ones(21), (30, 40)).transpose(2, 0, 1)
    m = rc.mask(probs, 5)
    assert m.shape == (30, 40) and m.dtype == bool
    assert np.array_equal(m, probs[5] >= rc.threshold(probs, 5))
    assert RiskControl(0.1, max_area=1e-9).fit(stats).mask(probs, 5) is None
