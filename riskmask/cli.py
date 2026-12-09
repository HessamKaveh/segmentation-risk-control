"""riskmask command line.

    riskmask demo photo.jpg [--model deeplabv3|lraspp] [--calibration adaptive|size|clean] [--out out.png]
    riskmask calibrate stats_a.npz [stats_b.npz ...] --out my_camera.json [--by confidence] [--max-area 3]
    riskmask list
"""
import argparse
import glob
import os

import numpy as np

from .control import RiskControl
from .stats import ObjectStats

CAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibrations")
WEIGHTS = "https://github.com/HessamKaveh/segmentation-risk-control/releases/download/v2.0.0/{}.pt"
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
           "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]


def calibration(model, name):
    return RiskControl.load(os.path.join(CAL_DIR, f"{model}_{name}.json"))


def load_model(name, device="cpu", weights=None):
    import torch

    from .models import build
    net = build(name, pretrained=False)
    sd = (torch.load(weights, map_location=device) if weights else
          torch.hub.load_state_dict_from_url(WEIGHTS.format(name), map_location=device, file_name=f"riskmask_{name}.pt"))
    net.load_state_dict(sd)
    return net.to(device).eval()


def predict(net, image_bgr, device="cpu"):
    """Softmax probabilities (21, H, W) of a VOC model, with the flip test used in the study."""
    import cv2
    import torch
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    x = (cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - mean) / std
    x = torch.from_numpy(x.transpose(2, 0, 1).copy())[None].to(device)
    with torch.no_grad():
        logits = 0.5 * (net(x) + net(x.flip(3)).flip(3))
    return torch.softmax(logits, 1)[0].cpu().numpy()


def demo(a):
    import cv2
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    img = cv2.imread(a.image)
    if max(img.shape[:2]) > 640:
        f = 640 / max(img.shape[:2]); img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    probs = predict(load_model(a.model, dev, a.weights), img, dev)
    rc = calibration(a.model, a.calibration)
    pred = probs.argmax(0)
    out = img.copy()
    found = [c for c in range(1, 21) if (pred == c).mean() > 0.002]
    print(f"image confidence {probs.max(0).mean():.3f}")
    if not found:
        print("no object class found")
    for c in found:
        t = rc.threshold(probs, c)
        if t is None:
            print(f"{CLASSES[c]:>12}: ABSTAIN (this calibration would need a mask > {rc.max_area:.0f}x the object)")
            cv2.putText(out, f"{CLASSES[c]}: abstain", (10, 25 + 22 * found.index(c)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)
            continue
        m = (probs[c] >= t).astype(np.uint8)
        print(f"{CLASSES[c]:>12}: threshold {t:.4f}, mask {m.sum() / max((pred == c).sum(), 1):.2f}x the argmax mask")
        for mm, colour in [((pred == c).astype(np.uint8), (255, 255, 255)), (m, (0, 200, 255))]:
            cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cs, -1, colour, 2)
    cv2.imwrite(a.out, out)
    print(f"wrote {a.out}  (white: argmax mask, orange: risk-controlled mask)")


def calibrate(a):
    S = ObjectStats.concat([ObjectStats(f) for f in a.stats]) if len(a.stats) > 1 else ObjectStats(a.stats[0])
    rc = RiskControl(a.alpha, a.guarantee, a.beta, None if a.by == "none" else a.by, a.bins, a.max_area).fit(S)
    rc.save(a.out)
    for g in sorted(rc.k):
        print(f"group {g}: {rc.n_group[g]} objects, threshold {rc.edges_t[rc.k[g]]:.4f}, "
              f"median mask {rc.area[g]:.2f}x object")
    print(f"wrote {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="riskmask", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("demo", help="segment one image with a shipped model and calibration")
    d.add_argument("image"); d.add_argument("--model", default="deeplabv3", choices=["deeplabv3", "lraspp"])
    d.add_argument("--calibration", default="adaptive", choices=["adaptive", "size", "clean"])
    d.add_argument("--out", default="riskmask_demo.png")
    d.add_argument("--weights", default=None, help="local state dict (default: download from the v2.0.0 release)")
    c = sp.add_parser("calibrate", help="fit a calibration on your own labelled images (stats from object_stats)")
    c.add_argument("stats", nargs="+"); c.add_argument("--out", required=True)
    c.add_argument("--alpha", type=float, default=0.1); c.add_argument("--beta", type=float, default=0.1)
    c.add_argument("--guarantee", default="mean", choices=["mean", "per-object"])
    c.add_argument("--by", default="confidence", choices=["none", "class", "size", "confidence", "confidence+size"])
    c.add_argument("--bins", type=int, default=4); c.add_argument("--max-area", type=float, default=None)
    sp.add_parser("list", help="list the shipped calibrations")
    a = ap.parse_args(argv)
    if a.cmd == "demo":
        demo(a)
    elif a.cmd == "calibrate":
        calibrate(a)
    else:
        for f in sorted(glob.glob(os.path.join(CAL_DIR, "*.json"))):
            rc = RiskControl.load(f)
            print(f"{os.path.basename(f)[:-5]:<22} by={rc.by}, alpha={rc.alpha}, max_area={rc.max_area}, "
                  f"{len(rc.k)} group(s)")


if __name__ == "__main__":
    main()
