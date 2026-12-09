"""Per-object statistics from which any threshold mask can be evaluated exactly, without the images.

An "object" is one (image, class) pair present in the ground truth. For every object we keep histograms of the
model's probability for that class, p_c, over its interior pixels, its boundary pixels (<= 3 px from the edge) and
all other valid pixels, on a fixed grid of thresholds. A threshold mask {p_c >= t} at any grid edge t then has an
exactly known miss rate (false-negative rate) and false-positive area.

Next to the histograms, every object gets features that are available at test time, without labels:
  soft_area   sum of p_c over the image / image area        (how large the model thinks the object is)
  pred_area   pixels whose argmax is c / image area
  img_conf    mean over the image of the top softmax probability (how sure the model is about the whole image)
  img_sharp   variance of the Laplacian of the grey image, log10 (a classic blur measure)
  img_bright  mean grey level in [0, 1]
"""
import numpy as np

EDGES = np.unique(np.r_[0.0, np.geomspace(1e-6, 0.01, 300), np.linspace(0.01, 1.0, 700), 1.0 + 1e-9])
KEYS = ["img", "cls", "n_gt", "n_boundary", "h_int", "h_bnd", "h_neg", "argmax_hit",
        "n_pix", "soft_area", "pred_area", "img_conf", "img_sharp", "img_bright"]


def image_features(probs, image_bgr=None):
    """Label-free features of one image. probs: (C, H, W) softmax; image_bgr: (H, W, 3) uint8 or None."""
    f = {"img_conf": float(probs.max(0).mean()), "img_sharp": np.nan, "img_bright": np.nan}
    if image_bgr is not None:
        import cv2
        g = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        f["img_sharp"] = float(np.log10(cv2.Laplacian(g, cv2.CV_64F).var() + 1e-6))
        f["img_bright"] = float(g.mean() / 255.0)
    return f


def object_features(probs, cls, pred=None):
    """Label-free size features of class cls in one image."""
    pred = probs.argmax(0) if pred is None else pred
    hw = probs.shape[1] * probs.shape[2]
    return {"soft_area": float(probs[cls].sum() / hw), "pred_area": float((pred == cls).sum() / hw)}


def object_stats(probs, label, image_bgr=None, img_id=0, ignore=255, edges=EDGES):
    """List of per-object records for one image. probs: (C, H, W) softmax, label: (H, W) int, 0 = background."""
    import cv2
    valid = label != ignore
    pred = probs.argmax(0)
    imf = image_features(probs, image_bgr)
    out = []
    for c in np.unique(label[valid]):
        if c == 0:
            continue
        g = label == c
        dist = cv2.distanceTransform(g.astype(np.uint8), cv2.DIST_L2, 3)
        bnd = g & (dist <= 3)
        pc = probs[c]
        r = {"img": int(img_id), "cls": int(c), "n_gt": int(g.sum()), "n_boundary": int(bnd.sum()),
             "h_int": np.histogram(pc[g & ~bnd], edges)[0].astype(np.int32),
             "h_bnd": np.histogram(pc[bnd], edges)[0].astype(np.int32),
             "h_neg": np.histogram(pc[valid & ~g], edges)[0].astype(np.int32),
             "argmax_hit": int((pred[g] == c).sum()), "n_pix": int(label.size)}
        r.update(object_features(probs, c, pred)); r.update(imf)
        out.append(r)
    return out


class ObjectStats:
    """Per-object miss-rate and mask-area curves over the threshold grid (from records or an .npz file)."""

    def __init__(self, src):
        z = np.load(src) if isinstance(src, str) else {k: np.array([r[k] for r in src]) for k in src[0]}
        self.img, self.cls, self.n = z["img"], z["cls"], z["n_gt"].astype(np.float64)
        gt = z["h_int"] + z["h_bnd"]
        z0 = np.zeros((len(self.n), 1))
        miss = np.hstack([z0, np.cumsum(gt, 1)])                              # missed pixels at threshold k
        neg = z["h_neg"]
        fp = neg.sum(1, keepdims=True) - np.hstack([z0, np.cumsum(neg, 1)])
        n_bnd = np.maximum(z["n_boundary"], 1)[:, None]
        self.fnr = (miss / self.n[:, None]).astype(np.float32)                # (objects, K), non-decreasing in k
        self.area = ((self.n[:, None] - miss + fp) / self.n[:, None]).astype(np.float32)  # mask / object area
        self.fnr_bnd = (np.hstack([z0, np.cumsum(z["h_bnd"], 1)]) / n_bnd).astype(np.float32)
        self.argmax_fnr = 1 - z["argmax_hit"] / self.n
        self.confusion = z["confusion"] if "confusion" in z else None
        self.edges = z["edges"] if "edges" in z else EDGES
        self.features = {k: np.asarray(z[k], np.float64) for k in
                         ["soft_area", "pred_area", "img_conf", "img_sharp", "img_bright"] if k in z}
        self.K = self.fnr.shape[1]

    def __len__(self):
        return len(self.n)

    def subset(self, idx):
        s = object.__new__(ObjectStats)
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(self.n) and k not in ("edges", "confusion"):
                v = v[idx]
            elif k == "features":
                v = {f: a[idx] for f, a in v.items()}
            setattr(s, k, v)
        return s

    def miou(self):
        cf = self.confusion
        return float((np.diag(cf) / (cf.sum(0) + cf.sum(1) - np.diag(cf) + 1e-9)).mean())

    @staticmethod
    def concat(parts, img_offsets=None):
        s = object.__new__(ObjectStats)
        p0 = parts[0]
        for k, v in p0.__dict__.items():
            if k == "features":
                v = {f: np.concatenate([p.features[f] for p in parts]) for f in v}
            elif isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(p0.n) and k not in ("edges", "confusion"):
                v = np.concatenate([getattr(p, k) for p in parts])
            setattr(s, k, v)
        s.confusion = None
        return s
