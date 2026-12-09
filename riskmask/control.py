"""Risk-controlled segmentation masks: choose the probability threshold t of the mask {p_c >= t}.

    rc = RiskControl(alpha=0.1, by="confidence").fit(stats)     # stats: ObjectStats from labelled images
    mask = rc.mask(probs, cls)                                   # None = abstain (image too degraded)

Guarantees (on new images exchangeable with the calibration images of the same group):
  guarantee="mean"        conformal risk control (Angelopoulos et al., 2022):  E[miss rate] <= alpha
  guarantee="per-object"  split conformal on each object's largest safe threshold:  P(miss rate <= beta) >= 1 - alpha

by= chooses the groups that get their own threshold (Mondrian calibration):
  None          one threshold
  "class"       one per class
  "size"        bins of the predicted object size (soft area), known at test time
  "confidence"  bins of the image's mean top-softmax probability, known at test time; tracks camera degradation
  "confidence+size"  both
max_area: a group whose calibrated median mask / object area exceeds this abstains (mask() returns None).
"""
import json

import numpy as np

from .stats import EDGES, image_features, object_features


def crc_k(fnr, alpha):
    """Largest grid index k with n/(n+1) mean FNR(k) + 1/(n+1) <= alpha (0 = most conservative)."""
    n = len(fnr)
    if n == 0:
        return 0
    risk = n / (n + 1) * fnr.mean(0) + 1 / (n + 1)
    ok = np.where(risk <= alpha)[0]
    return int(ok.max()) if len(ok) else 0


def per_object_k(fnr, alpha, beta):
    """Split-conformal rank of the objects' largest safe thresholds (FNR <= beta)."""
    t = (fnr <= beta).sum(1) - 1
    j = int(np.floor((len(t) + 1) * alpha))
    return 0 if j < 1 else int(np.sort(t)[j - 1])


class RiskControl:
    def __init__(self, alpha=0.1, guarantee="mean", beta=0.1, by=None, n_bins=4, max_area=None, min_group=30):
        assert guarantee in ("mean", "per-object")
        assert by in (None, "class", "size", "confidence", "confidence+size")
        self.alpha, self.guarantee, self.beta, self.by = alpha, guarantee, beta, by
        self.n_bins, self.max_area, self.min_group = n_bins, max_area, min_group
        self.edges_t = EDGES
        self.bin_edges, self.k, self.area, self.n_group = {}, {}, {}, {}

    # ---- groups -------------------------------------------------------------------------------------------
    def _feature_groups(self, feats, cls):
        """Group key per object from its label-free features (dict of arrays) and class."""
        n = len(cls)
        if self.by is None:
            return np.zeros(n, int)
        if self.by == "class":
            return np.asarray(cls, int)
        parts = []
        for f in self.by.split("+"):
            key = {"size": "soft_area", "confidence": "img_conf"}[f]
            parts.append(np.digitize(np.log(np.asarray(feats[key]) + 1e-9) if f == "size" else feats[key],
                                     self.bin_edges[f]))
        g = parts[0]
        for p in parts[1:]:
            g = g * (self.n_bins + 1) + p
        return g

    def fit(self, stats):
        """stats: ObjectStats (from riskmask.stats) of labelled calibration images."""
        for f in (self.by or "").split("+"):
            if f in ("size", "confidence"):
                key = {"size": "soft_area", "confidence": "img_conf"}[f]
                v = stats.features[key]
                v = np.log(v + 1e-9) if f == "size" else v
                self.bin_edges[f] = np.quantile(v, np.linspace(0, 1, self.n_bins + 1)[1:-1])
        g = self._feature_groups(stats.features, stats.cls)
        k_all = self._k(stats.fnr)
        self.k, self.area, self.n_group = {}, {}, {}
        for gv in np.unique(g):
            sel = g == gv
            k = self._k(stats.fnr[sel]) if sel.sum() >= self.min_group else min(k_all, self._k(stats.fnr[sel]))
            self.k[int(gv)] = k
            self.area[int(gv)] = float(np.median(stats.area[sel, k]))
            self.n_group[int(gv)] = int(sel.sum())
        self.k_default = k_all
        return self

    def _k(self, fnr):
        return crc_k(fnr, self.alpha) if self.guarantee == "mean" else per_object_k(fnr, self.alpha, self.beta)

    # ---- applying -----------------------------------------------------------------------------------------
    def group_k(self, feats, cls):
        """Threshold index per object (-1 = abstain) from label-free features."""
        g = self._feature_groups(feats, cls)
        k = np.array([self.k.get(int(v), self.k_default) for v in g])
        if self.max_area is not None:
            big = np.array([self.area.get(int(v), np.inf) > self.max_area for v in g])
            k = np.where(big, -1, k)
        return k

    def threshold(self, probs, cls, image_bgr=None):
        """Probability threshold for class cls in this image, or None to abstain."""
        f = image_features(probs); f.update(object_features(probs, cls))
        k = self.group_k({a: np.array([b]) for a, b in f.items()}, np.array([cls]))[0]
        return None if k < 0 else float(self.edges_t[k])

    def mask(self, probs, cls):
        """Boolean mask {p_cls >= t} for one image (probs: (C, H, W) softmax), or None to abstain."""
        t = self.threshold(probs, cls)
        return None if t is None else probs[cls] >= t

    # ---- persistence --------------------------------------------------------------------------------------
    def to_dict(self):
        return {"alpha": self.alpha, "guarantee": self.guarantee, "beta": self.beta, "by": self.by,
                "n_bins": self.n_bins, "max_area": self.max_area, "min_group": self.min_group,
                "bin_edges": {k: v.tolist() for k, v in self.bin_edges.items()},
                "k": self.k, "area": self.area, "n_group": self.n_group, "k_default": self.k_default,
                "thresholds": {g: float(self.edges_t[k]) for g, k in self.k.items()}}

    def save(self, path):
        json.dump(self.to_dict(), open(path, "w"), indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        rc = cls(d["alpha"], d["guarantee"], d["beta"], d["by"], d["n_bins"], d["max_area"], d["min_group"])
        rc.bin_edges = {k: np.array(v) for k, v in d["bin_edges"].items()}
        rc.k = {int(g): int(v) for g, v in d["k"].items()}
        rc.area = {int(g): float(v) for g, v in d["area"].items()}
        rc.n_group = {int(g): int(v) for g, v in d["n_group"].items()}
        rc.k_default = int(d["k_default"])
        return rc
