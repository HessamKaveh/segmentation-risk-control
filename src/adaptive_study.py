"""Part 2: can a risk-controlled mask adapt to the image without labels?

    python src/infer.py --part 2        # cache/v2/stats_{model}_voc_{condition}.npz (clean + 6 corruptions x 3)
    python src/adaptive_study.py        # results/adaptive/adaptive.json + figures, riskmask/calibrations/*.json

Part 1 found two gaps in a single risk-controlled threshold: small objects miss twice the target, and every camera
degradation breaks the guarantee. Both need information about the object or the image at test time. Here the
threshold is chosen per group of a label-free feature (Mondrian risk control, riskmask.RiskControl):
  size        bins of the predicted (soft) object area
  confidence  bins of the image's mean top-softmax probability
and tested where it matters: on a camera degradation that was *not* in the calibration set
(leave-one-corruption-type-out over 6 types).

Calibration / test = random 50/50 split of VOC val *images* (an image and its corrupted copies are always on the
same side), repeated REPEATS times; brackets are 2.5 to 97.5 % ranges over the repeats.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import corruptions  # noqa: E402
from riskmask import ObjectStats, RiskControl  # noqa: E402
from riskmask.control import crc_k  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE, OUT = os.path.join(ROOT, "cache", "v2"), os.path.join(ROOT, "results", "adaptive")
CAL_DIR = os.path.join(ROOT, "riskmask", "calibrations")
MODELS = {"deeplabv3": "DeepLabV3-ResNet50", "lraspp": "LR-ASPP-MobileNetV3"}
ALPHA, BETA, BINS, MAX_AREA = 0.10, 0.10, 4, 3.0
REPEATS = int(os.environ.get("REPEATS", 100))
TYPES = corruptions.ALL
CONDS = ["clean"] + [f"{t}_s{s}" for t in TYPES for s in (1, 2, 3)]


def load(m):
    return {c: ObjectStats(os.path.join(CACHE, f"stats_{m}_voc_{c}.npz")) for c in CONDS}


def agg(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return None
    return {"mean": float(v.mean()), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}


def score(S, idx, k):
    """Mean miss, share of objects missing > BETA, median mask/object area, abstain rate; k = -1 abstains."""
    acc = k >= 0
    if acc.sum() == 0:
        return {"mean_fnr": np.nan, "under_covered": np.nan, "median_area": np.nan, "abstain": 1.0}
    fnr = S.fnr[idx[acc], k[acc]]
    area = S.area[idx[acc], k[acc]]
    return {"mean_fnr": fnr.mean(), "under_covered": (fnr > BETA).mean(), "median_area": np.median(area),
            "abstain": 1 - acc.mean()}


def split(S, seed):
    imgs = np.unique(S.img)
    cal = np.random.default_rng(seed).permutation(imgs)[: len(imgs) // 2]
    c = np.isin(S.img, cal)
    return np.where(c)[0], np.where(~c)[0]


def predict(rc, S, idx):
    return rc.group_k({f: S.features[f][idx] for f in S.features}, S.cls[idx])


# ---------------------------------------------------------------------------------------------------------
def size_study(D):
    """Clean images: one threshold vs per-class vs bins of predicted size vs bins of the true size (oracle)."""
    S = D["clean"]
    q = np.quantile(S.n, [1 / 3, 2 / 3])           # true-size terciles, as in part 1
    tsize = np.digitize(S.n, q)
    res = {}
    for name in ["single", "class", "size", "size_oracle", "size_per_object"]:
        rows = []
        for r in range(REPEATS):
            ci, ti = split(S, r)
            if name == "size_oracle":
                ks = {g: crc_k(S.fnr[ci][tsize[ci] == g], ALPHA) for g in range(3)}
                k = np.array([ks[g] for g in tsize[ti]])
            else:
                by = {"single": None, "class": "class", "size": "size", "size_per_object": "size"}[name]
                rc = RiskControl(ALPHA, "per-object" if name == "size_per_object" else "mean", BETA, by, BINS)
                k = predict(rc.fit(S.subset(ci)), S, ti)
            row = {"all": score(S, ti, k)}
            for g, gname in enumerate(["small", "medium", "large"]):
                sel = tsize[ti] == g
                row[gname] = score(S, ti[sel], k[sel])
            rows.append(row)
        res[name] = {grp: {met: agg([r[grp][met] for r in rows]) for met in rows[0][grp]} for grp in rows[0]}
    # how well the predicted size ranks the true size
    res["spearman_soft_area_vs_true_area"] = float(spearmanr(S.features["soft_area"], S.n)[0])
    return res


def signal_study(D, rc_clean_k):
    """Does a label-free feature track the damage? Per condition: mean feature vs miss at the clean threshold."""
    rows = {}
    for c, S in D.items():
        fnr = S.fnr[:, rc_clean_k]
        rows[c] = {"miss_at_clean_threshold": float(fnr.mean()),
                   **{f: float(np.nanmean(S.features[f])) for f in ["img_conf", "img_sharp", "img_bright"]}}
    out = {"per_condition": rows, "spearman_vs_miss": {}}
    miss = [rows[c]["miss_at_clean_threshold"] for c in CONDS]
    for f in ["img_conf", "img_sharp", "img_bright"]:
        out["spearman_vs_miss"][f] = float(spearmanr([rows[c][f] for c in CONDS], miss)[0])
    # object level, over all conditions pooled
    allf = np.concatenate([D[c].features["img_conf"] for c in CONDS])
    allm = np.concatenate([D[c].fnr[:, rc_clean_k] for c in CONDS])
    out["spearman_object_level_img_conf"] = float(spearmanr(allf, allm)[0])
    return out


def leave_one_out(D):
    """Calibrate on clean + 5 corruption types (cal images), test on the 6th type (test images)."""
    methods = {"clean": dict(by=None), "pooled": dict(by=None), "size": dict(by="size"),
               "confidence": dict(by="confidence"), "confidence+size": dict(by="confidence+size"),
               "confidence+size+abstain": dict(by="confidence+size", max_area=MAX_AREA),
               "recalibrated": dict(by=None)}
    res = {}
    for held in TYPES:
        test_conds = ["clean"] + [f"{held}_s{s}" for s in (1, 2, 3)]
        pool_conds = ["clean"] + [f"{t}_s{s}" for t in TYPES if t != held for s in (1, 2, 3)]
        rows = {m: {c: [] for c in test_conds} for m in methods}
        for r in range(REPEATS):
            ci, ti = split(D["clean"], r)
            cal_imgs = set(D["clean"].img[ci].tolist())
            sub = {}
            for c in CONDS:
                S = D[c]
                cm = np.isin(S.img, list(cal_imgs))
                sub[c] = (np.where(cm)[0], np.where(~cm)[0])
            pool = ObjectStats.concat([D[c].subset(sub[c][0]) for c in pool_conds])
            fitted = {}
            for m, kw in methods.items():
                if m == "clean":
                    fitted[m] = RiskControl(ALPHA, n_bins=BINS, **kw).fit(D["clean"].subset(sub["clean"][0]))
                elif m != "recalibrated":
                    fitted[m] = RiskControl(ALPHA, n_bins=BINS, **kw).fit(pool)
            for c in test_conds:
                S, tidx = D[c], sub[c][1]
                for m in methods:
                    if m == "recalibrated":          # the oracle of part 1: labelled data of this very condition
                        k = np.full(len(tidx), crc_k(S.fnr[sub[c][0]], ALPHA))
                    else:
                        k = predict(fitted[m], S, tidx)
                    rows[m][c].append(score(S, tidx, k))
        res[held] = {m: {c: {met: agg([x[met] for x in rows[m][c]]) for met in rows[m][c][0]} for c in test_conds}
                     for m in methods}
        print(held, {m: round(res[held][m][f"{held}_s3"]["mean_fnr"]["mean"], 3) for m in methods}, flush=True)
    return res


def ship(D, m):
    """Calibrations shipped with the package: fitted on all of VOC val (all 19 conditions for the adaptive one)."""
    os.makedirs(CAL_DIR, exist_ok=True)
    allc = ObjectStats.concat([D[c] for c in CONDS])
    for name, rc, S in [("clean", RiskControl(ALPHA), D["clean"]),
                        ("size", RiskControl(ALPHA, by="size", n_bins=BINS), D["clean"]),
                        ("adaptive", RiskControl(ALPHA, by="confidence+size", n_bins=BINS, max_area=MAX_AREA),
                         allc)]:
        rc.fit(S)
        d = rc.to_dict()
        d["model"], d["calibrated_on"] = m, ("VOC 2012 val, clean" if S is D["clean"] else
                                             "VOC 2012 val, clean + 6 corruptions x 3 severities")
        json.dump(d, open(os.path.join(CAL_DIR, f"{m}_{name}.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------------------
def figures(R):
    m = "deeplabv3"
    L = R["models"][m]["leave_one_out"]
    col = {"clean": "#1f4e9c", "pooled": "#7f7f7f", "confidence": "#e69f00", "confidence+size": "#2ca02c",
           "confidence+size+abstain": "#c0392b", "recalibrated": "#bbbbbb"}
    lab = {"clean": "calibrated on clean (part 1)", "pooled": "calibrated on clean + 5 other corruptions",
           "confidence": "... one threshold per image-confidence bin",
           "confidence+size": "... per image-confidence x predicted-size bin",
           "confidence+size+abstain": f"... and abstain if the bin's mask > {MAX_AREA:.0f}x object",
           "recalibrated": "oracle: recalibrated on the held-out corruption"}
    fig, axs = plt.subplots(2, len(TYPES), figsize=(3.1 * len(TYPES), 6.2), sharey="row")
    for j, t in enumerate(TYPES):
        xs = ["clean"] + [f"{t}_s{s}" for s in (1, 2, 3)]
        for meth in col:
            y = [L[t][meth][c]["mean_fnr"]["mean"] if L[t][meth][c]["mean_fnr"] else np.nan for c in xs]
            axs[0, j].plot(range(4), y, "o-", color=col[meth], label=lab[meth], lw=1.5, ms=4)
            a = [L[t][meth][c]["median_area"]["mean"] if L[t][meth][c]["median_area"] else np.nan for c in xs]
            axs[1, j].plot(range(4), a, "o-", color=col[meth], lw=1.5, ms=4)
        ab = [L[t]["confidence+size+abstain"][c]["abstain"]["mean"] for c in xs]
        for i, v in enumerate(ab):
            if v > 0.005:
                axs[0, j].annotate(f"{100 * v:.0f}%\nrefused", (i, 0.015), fontsize=6.5, ha="center", color="#c0392b")
        axs[0, j].axhline(ALPHA, color="k", ls="--", lw=1)
        axs[0, j].set_title(f"held out: {t.replace('_', ' ')}", fontsize=10)
        for ax in axs[:, j]:
            ax.set_xticks(range(4)); ax.set_xticklabels(["clean", "sev 1", "sev 2", "sev 3"], fontsize=8)
            ax.grid(alpha=.3)
        axs[1, j].set_yscale("log")
    axs[0, 0].set_ylabel("mean share of object\npixels missed"); axs[1, 0].set_ylabel("median mask / object area")
    axs[0, 0].set_ylim(0, 0.7)
    h, lb = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"{MODELS[m]}: a corruption type the calibration never saw", fontsize=11)
    plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.savefig(os.path.join(OUT, "leave_one_out.png"), dpi=130); plt.close()

    # size
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, m in enumerate(R["models"]):
        Z = R["models"][m]["size"]
        names = [("single", "one threshold (part 1)", "#1f4e9c"), ("class", "per class (part 1)", "#6a8fd6"),
                 ("size", "per predicted-size bin", "#2ca02c"), ("size_oracle", "per true-size tercile (oracle)",
                                                                  "#bbbbbb")]
        for k, (n, lb, c) in enumerate(names):
            axs[j].bar(np.arange(3) + (k - 1.5) * 0.2, [Z[n][g]["mean_fnr"]["mean"] for g in ["small", "medium",
                                                                                                "large"]],
                       0.2, color=c, label=lb)
        axs[j].axhline(ALPHA, color="k", ls="--", lw=1); axs[j].set_title(MODELS[m], fontsize=10)
        axs[j].set_xticks(range(3)); axs[j].set_xticklabels(["small", "medium", "large"]); axs[j].grid(axis="y", alpha=.3)
    axs[0].set_ylabel("mean share of object pixels missed"); axs[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "size.png"), dpi=130); plt.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    R = {"alpha": ALPHA, "beta": BETA, "bins": BINS, "max_area": MAX_AREA, "repeats": REPEATS, "conditions": CONDS,
         "models": {}}
    for m in MODELS:
        D = load(m)
        k_clean = RiskControl(ALPHA).fit(D["clean"]).k[0]
        M = R["models"][m] = {"miou": {c: D[c].miou() for c in CONDS}, "n_objects": len(D["clean"])}
        M["size"] = size_study(D)
        print(m, "size", {n: round(M["size"][n]["small"]["mean_fnr"]["mean"], 3) for n in M["size"]
                          if isinstance(M["size"][n], dict)}, flush=True)
        M["signal"] = signal_study(D, k_clean)
        print(m, "signal", M["signal"]["spearman_vs_miss"], flush=True)
        M["leave_one_out"] = leave_one_out(D)
        ship(D, m)
        json.dump(R, open(os.path.join(OUT, "adaptive.json"), "w"), indent=1)
    figures(R)


if __name__ == "__main__":
    main()
