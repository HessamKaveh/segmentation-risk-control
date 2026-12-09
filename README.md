# riskmask: can a segmentation mask come with a guarantee?

[![CI](https://github.com/HessamKaveh/segmentation-risk-control/actions/workflows/ci.yml/badge.svg)](https://github.com/HessamKaveh/segmentation-risk-control/actions/workflows/ci.yml) ![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24465851.svg)](https://doi.org/10.5281/zenodo.24465851)

A robot that grasps or avoids an object needs to know where the **whole** object is. A standard segmentation mask from a good network misses on average 28 % of each object's pixels, with no promise attached. **`riskmask`** chooses the mask threshold with conformal risk control, so that the share of missed object pixels stays below a target (10 % here) on new images. It can also give small and large objects their own threshold, and adapt to a degraded camera, using only what the network itself reports at test time.

The repository contains the package and two studies on PASCAL VOC with two networks (DeepLabV3-ResNet50, 73.3 % mIoU; LR-ASPP-MobileNetV3, 68.2 %). Part 1 asks what a single calibrated threshold guarantees and where it breaks. Part 2 asks whether label-free information about the object and the image can repair those failures, including on a camera degradation the calibration never saw.

## Quickstart

```bash
pip install "riskmask @ git+https://github.com/HessamKaveh/segmentation-risk-control"           # numpy + OpenCV only
pip install "riskmask[models] @ git+https://github.com/HessamKaveh/segmentation-risk-control"   # + the two trained VOC models
riskmask demo photo.jpg                      # downloads DeepLabV3 (160 MB) from the release, writes riskmask_demo.png
```

With your own network and labelled images from your own camera:

```python
from riskmask import RiskControl, ObjectStats, object_stats

records = []
for i, (probs, label, image) in enumerate(calibration_set):   # probs: (C, H, W) softmax, label: (H, W), 0 = background
    records += object_stats(probs, label, image, img_id=i)
rc = RiskControl(alpha=0.1, by="size").fit(ObjectStats(records))   # one threshold per predicted-size bin
rc.save("my_camera.json")

mask = rc.mask(probs, cls)       # boolean mask with E[missed share of the object] <= 10 %; None = abstain
```

`by=None | "class" | "size" | "confidence" | "confidence+size"`, `guarantee="mean"` (average miss ≤ α) or `"per-object"` (≥ 1 − α of objects miss ≤ β), and `max_area=3` to abstain when a group needs masks larger than 3 × the object. `riskmask calibrate` does the same from saved statistics, and `riskmask list` shows the six shipped calibrations (both models × `clean`, `size`, `adaptive`).

---

## Part 2: can the mask adapt to the image, without labels?

Part 1 found two holes in a single calibrated threshold: **small objects miss twice the target** (21 %), and **every camera degradation breaks the guarantee** (up to 56 % missed). Both need test-time information about the object or the image. Part 2 calibrates one threshold per group of a label-free feature (Mondrian risk control) and tests it where it matters.

* **Predicted size**: the model's soft area of the class (sum of p<sub>c</sub>), 4 quantile bins. Its rank correlation with the true object size is 0.89.
* **Image confidence**: the mean top-softmax probability over the image, 4 bins.
* **Unseen degradation**: six corruption types (motion blur, Gaussian noise, low light, JPEG, and two new ones, defocus blur and overexposure), three severities each. Calibration uses clean images plus five types, and the test uses the sixth (leave one type out).

Same protocol as part 1: VOC 2012 val (1,449 images, 2,148 objects), split 50/50 by image, and an image and its corrupted copies are always on the same side. Results are averaged over 100 repeats (`src/adaptive_study.py`).

| # | Question | Finding |
|---|---|---|
| 1 | **Does a size-dependent threshold protect small objects?** | **Yes, as well as knowing the true size.** Calibrated per predicted-size bin, small objects miss **9.2 %** instead of 20.9 % (LR-ASPP: 9.3 % instead of 21.6 %). An oracle with the true size gets 9.8 %. The overall mean stays at 9.7 %. Small objects pay with larger masks (4.2 × the object instead of 1.8 ×), and large objects get tighter ones (0.96 ×), so the median mask shrinks from 1.36 × to **1.11 ×**. The guarantee holds per *predicted* size bin, so the largest true objects end slightly above target (11.6 %). |
| 2 | **Does image confidence tell when the camera degrades?** | **Across conditions, yes. Image by image, no.** Over the 19 conditions, mean image confidence tracks the damage (Spearman −0.94 with the miss rate for DeepLabV3, −0.59 for LR-ASPP; a blur measure gives −0.51, brightness 0.14). For single objects the correlation is −0.11. Thresholds per confidence bin therefore perform like one pooled threshold (average miss at the heaviest unseen corruption: 20.0 % vs 20.6 %). |
| 3 | **Does calibrating on other corruptions cover a new one?** | **Partly.** Calibrated on clean images only (part 1), the average miss at severity 3 of the unseen type is 49 %. Calibrated on clean + five other types, it is 21 %, but clean images then get over-cautious masks (2.3 % miss, 2.9 × the object). Adding size bins (confidence × size) fixes the clean cost (**6.4 %, 1.17 ×**, tighter than part 1's 1.36 ×) and brings the unseen-type miss to 7.3 / 9.8 / **14.0 %** at severities 1 / 2 / 3. |
| 4 | **Can it say "I can't" instead of inflating the mask?** | **Yes, at a price.** With abstention for any bin whose calibrated mask exceeds 3 × the object, the median accepted mask stays between 1.09 × (clean) and 1.41 × (severity 3) on average over the six types, and 44 % of objects at severity 3 are refused, but so are **12 % on clean images**. The miss on accepted objects at severity 3 stays at 13.9 % on average. Recalibrating on the unseen type itself (the oracle) meets 10 % exactly, with masks 4.6 × the object. |
| 5 | **Which degradation is still not covered?** | **Overexposure.** It is the only brightening in the set, and nothing in the calibration pool resembles it: 33 % missed at severity 3 with size bins, 21 % with abstention. Defocus blur, by contrast, stays at 8.9 % when the pool contains motion blur. Coverage of unseen shifts depends on having something similar in the calibration data. |

LR-ASPP shows the same pattern (unseen-type severity 3: 41 % → 14.5 % with confidence × size; abstention refuses 18 % of clean objects and 50 % at severity 3). All numbers are in `results/adaptive/adaptive.json`.

<p align="center"><img src="results/adaptive/size.png" width="80%"></p>

![leave one out](results/adaptive/leave_one_out.png)

*Each column holds one corruption type out of the calibration. Top: mean share of object pixels missed (target 10 %, dashed); red labels give the share of objects refused by the abstaining variant. Bottom: median mask / object area (log scale). The blue line is part 1's clean calibration, and the light grey line is the oracle recalibrated on the held-out type.*

**Practical takeaway.** Calibrate per predicted size: it is free at test time, fixes small objects and makes the average mask tighter. Calibrate on as many kinds of degradation as you can collect, because a pool of other corruptions covers most of an unseen one, but not a qualitatively new one (overexposure here). Image confidence is a useful alarm for a camera that has degraded as a whole, not a per-image correction.

Reproduce part 2 (VOC 2012 trainval from http://host.robots.ox.ac.uk/pascal/VOC/voc2012/; the val labels in `SegmentationClass` are enough, SBD is only needed for training):

```bash
pip install -r requirements.txt && pip install -e .
export VOC_DIR=/path/to/voc            # contains VOCdevkit/VOC2012
python src/infer.py --part 2           # 2 models x 19 conditions -> cache/v2/ (~40 min on an RTX 500 Ada)
python src/adaptive_study.py           # results/adaptive/ + riskmask/calibrations/ (~10 min)
```

---

## Part 1: what does one calibrated threshold guarantee?

Part 1 tests whether **conformal risk control** (Angelopoulos et al., 2022) can turn an ordinary segmentation
network into one with a statistical guarantee on missed object pixels. It measures what that guarantee costs, who it
fails to protect, and whether it survives the corruptions a robot camera actually produces (motion blur, noise, low
light, JPEG) and a dataset shift (PASCAL VOC → Oxford-IIIT Pets).

![examples](results/figures/examples.png)
*DeepLabV3 on VOC val. White outline: ground-truth object. Columns: the standard argmax mask, a mask calibrated so
that on average ≤ 10 % of object pixels are missed, and a mask calibrated so that ≥ 90 % of objects have ≤ 10 % missed.
The rows were picked among hard cases (argmax misses > 30 %) of hard classes. The last row is the first image with
motion blur, using thresholds calibrated on clean images.*

### Key findings (part 1)

All numbers are on PASCAL VOC 2012 val: 1,449 images, 2,148 objects (one object = one class present in one image).
Calibration and test are a random 50/50 split by image, repeated 200 times. Brackets are 2.5 to 97.5 % ranges over
the repeats.

| # | Question | Finding |
|---|----------|---------|
| 1 | **How much of an object does a standard mask miss?** | A lot, even from a good model. DeepLabV3 (73.3 % mIoU) misses on average **27.6 %** [26.2, 28.7] of each object's pixels, and **52 %** of objects lose more than a tenth of their pixels. For small objects the mean miss is 48 %. |
| 2 | **Can a guarantee be bought, and at what price?** | Yes. Conformal risk control brings the mean miss down to **9.8 %** [7.7, 11.4] (target ≤ 10 %), with masks a median **1.36 ×** the true object area. A per-object guarantee (90 % of objects miss ≤ 10 %) holds at **9.7 %** [7.3, 12.1] of objects, but needs **1.75 ×** masks. |
| 3 | **Who is left unprotected by an average guarantee?** | Small objects and hard classes. With the average guarantee met, small objects still miss **20.8 %**, and bottle, chair, dining table and potted plant miss 20 to 27 %. Calibrating **per class** brings every class to ≤ 9.4 %, but small objects stay at 16.9 %. |
| 4 | **Does the guarantee survive a degraded camera?** | No. Calibrated on clean images, the "≤ 10 %" mask misses **56 %** under heavy motion blur, **52 %** in low light and **41 %** with strong JPEG. Even mild blur (severity 1) breaks it (18.7 %). The per-object guarantee degrades more slowly, but also fails (45 % under heavy blur). |
| 5 | **Does recalibrating on degraded images fix it?** | The guarantee comes back exactly (9.7 to 10.0 % in every condition), but the masks become useless: **3.9 to 5.5 ×** the object area at the heaviest blur, low light or JPEG. The guarantee is only as good as the model behind it. |
| 6 | **And under a dataset shift (VOC → Oxford Pets)?** | The opposite failure. Cats and dogs are easy, large objects, so the VOC-calibrated mask is **over-cautious** (0.7 % missed instead of 10 %). The guarantee holds, but at a precision cost. Shifts do not all break guarantees in the same direction. |

**Bottom line:** risk control is cheap to add (one threshold, about 700 calibration images) and does what it promises,
but only **on the data it was calibrated on, on average, and for the average object**. A robot that uses it needs a
calibration set from its own camera, a per-class (ideally per-size) calibration, and a way to detect when the image
has degraded.


### 1.1 Method

**Models.** Both are trained on VOC 2012 *train_aug* (10,582 images; SBD labels, val images excluded) from ImageNet
initialisation, with 384 × 384 crops, random scale 0.5 to 2, flips, SGD with poly decay and mixed precision. Testing
uses a flip at full resolution.

| model | iterations | VOC val mIoU |
|---|---|---|
| DeepLabV3, ResNet-50, output stride 16 | 20k, batch 8 | **73.3 %** |
| LR-ASPP, MobileNetV3-Large (real-time) | 15k, batch 16 | 68.2 % |

DeepLabV3 is a few points below published numbers (~76 to 77 %), because of the smaller crops and shorter schedule
on a 4 GB laptop GPU.

**Threshold masks.** For an object of class *c*, the mask is {pixels with softmax probability p<sub>c</sub> ≥ t}.
A lower *t* gives a larger mask with fewer missed pixels. `src/infer.py` stores, for every object, histograms of
p<sub>c</sub> over its pixels (interior and ≤ 3 px boundary) and over all other pixels, on a fixed grid of 1,000
thresholds. Any threshold can then be evaluated *exactly* without re-running the network. The miss rate is the
false-negative rate, FNR = share of the object's pixels outside the mask.

**How t is chosen** (`src/analyze.py`), with α = β = 0.1:

| method | rule | guarantee on new images |
|---|---|---|
| argmax | pixel goes to its most likely class | none |
| risk control (CRC) | largest t with n/(n+1)·mean FNR<sub>cal</sub>(t) + 1/(n+1) ≤ α | E[FNR] ≤ 10 % |
| CRC per class | the same, separately for each of the 20 classes | E[FNR \| class] ≤ 10 % |
| per-object | split-conformal quantile of each object's largest safe threshold | P(FNR ≤ 10 %) ≥ 90 % |

All of these guarantees assume that calibration and test images are exchangeable.

### 1.2 Results on clean VOC

![guarantees](results/figures/guarantees.png)

| model | method | mean miss | objects missing > 10 % | median mask / object area |
|---|---|---|---|---|
| DeepLabV3 | argmax | 27.6 % | 52.0 % | – |
| DeepLabV3 | CRC | **9.8 %** | 16.9 % | 1.36 |
| DeepLabV3 | CRC per class | 8.6 % | 15.4 % | 1.31 |
| DeepLabV3 | per-object | 5.7 % | **9.7 %** | 1.75 |
| LR-ASPP | argmax | 36.1 % | 60.3 % | – |
| LR-ASPP | CRC | **9.6 %** | 16.5 % | 1.60 |
| LR-ASPP | CRC per class | 8.6 % | 14.2 % | 1.58 |
| LR-ASPP | per-object | 5.4 % | **9.9 %** | 2.17 |

* **Both guarantees hold**, and each holds for what it promises. CRC controls the *average* miss, but 17 % of objects
  still lose more than a tenth. The per-object rule controls exactly that share.
* **The two methods are not more or less efficient, they sit on the same trade-off curve** (right panel, α swept from
  0.02 to 0.3). They just pick different points on it. The real choice is which promise the robot needs.
* **A better model buys a tighter mask, not a safer one.** At the same guarantee, DeepLabV3's masks are 1.36 × the object
  vs 1.60 × for LR-ASPP.
* **The misses concentrate on boundaries:** within 3 px of the edge, the CRC mask misses 13.7 % vs 7.9 % in the interior.

#### 1.2.1 Who an average guarantee leaves behind

![subgroups](results/figures/subgroups.png)

| object size (DeepLabV3) | argmax | CRC | CRC per class |
|---|---|---|---|
| small (< 10,380 px) | 48.2 % | **20.8 %** | 16.9 % |
| medium | 21.4 % | 5.4 % | 5.4 % |
| large (> 34,620 px) | 13.0 % | 3.1 % | 3.6 % |

A single threshold gives the average object its guarantee by over-protecting large objects and under-protecting small
ones. Per-class calibration fixes the class imbalance: all 20 classes land between 7.8 and 9.4 %. It does not fix size.
Size-conditional calibration needs a size estimate at test time, for example from the predicted mask. Part 2 does this.

### 1.3 Under camera degradation and dataset shift

![shift](results/figures/shift.png)

Thresholds are calibrated on clean VOC and applied to the same val images with a corruption (seeded, three
severities), or to the Oxford-IIIT Pet test set (3,669 images; cat/dog trimaps; the trimap's uncertain border is
ignored).

| condition (DeepLabV3) | mIoU | argmax miss | CRC miss (calibrated clean) | CRC miss (recalibrated) | recalibrated mask / object |
|---|---|---|---|---|---|
| clean | 73.3 | 27.6 % | 9.8 % | – | 1.36 |
| motion blur, sev. 1 / 3 | 59.5 / 21.8 | 39.6 / 77.9 % | **18.7 / 55.6 %** | 9.9 / 10.0 % | 2.29 / 5.04 |
| Gaussian noise, sev. 1 / 3 | 70.8 / 54.7 | 29.7 / 44.1 % | 11.1 / 20.8 % | 9.7 / 9.9 % | 1.45 / 2.65 |
| low light, sev. 1 / 3 | 67.8 / 21.6 | 34.2 / 79.7 % | 13.9 / **51.8 %** | 9.7 / 9.9 % | 1.66 / 5.50 |
| JPEG, sev. 1 / 3 | 67.7 / 34.8 | 34.8 / 69.8 % | 14.0 / 40.6 % | 9.7 / 9.9 % | 1.73 / 3.88 |
| Oxford Pets | – | 3.2 % | **0.7 %** | 9.9 % | 0.96 |

* **Every corruption breaks the clean guarantee, even at the mildest severity.** The model's probabilities shrink
  under degradation, so a threshold that was safe on clean images is too high.
* **Recalibration restores the guarantee exactly, in every condition, for both models.** Conformal methods do what they
  claim. The cost, however, is a mask 5 × the object under heavy blur or low light, which is useless for grasping.
  The right reaction to such images is to detect them and stop, not to segment them.
* **The per-object rule is more robust under shift** (blur sev. 3: 44.6 % vs 55.6 % miss), because it sits at a lower
  threshold, but it is not robust.
* **The Pets shift goes the other way:** large, easy objects make the VOC threshold over-cautious. Recalibrating on Pets
  data gives a *smaller* mask (0.96 × vs 1.05 ×) at exactly 10 % miss.

LR-ASPP shows the same pattern (`results/results.json`).

## Limitations

* The corruptions are synthetic. Real motion blur and sensor noise are spatially varying and correlated with scene content. The leave-one-type-out test of part 2 measures transfer between synthetic types, which is optimistic compared to a real new camera.
* VOC val is used for both calibration and test (disjoint images in every repeat). The guarantee is marginal over images *from VOC*. A robot needs calibration data from its own camera and scenes. The shipped calibrations are a starting point, not a guarantee for your camera.
* "Objects" are class regions per image, not instances. Two chairs in one image are one object here, since VOC semantic labels do not separate instances. Objects are defined by the ground-truth classes. At test time the classes to segment come from the network (the demo uses classes in the argmax), so a class the network misses entirely gets no mask.
* Part 2's calibration pool contains several corrupted copies of each image. Those are not independent, which makes the pooled calibration less stable than its size suggests.
* Only FNR is controlled. A mask could also be required to bound false positives (e.g. for free-space estimation), which leads to a two-sided problem.
* One training run per model.

## Reproduce part 1

```bash
pip install -r requirements.txt
# VOC 2012 trainval + SBD "SegmentationClassAug" labels in $VOC_DIR; Oxford-IIIT Pet in $PETS_DIR (see src/data.py)
python src/train.py --model deeplabv3 --iters 20000    # ~1 h on an RTX 500 Ada (4 GB)
python src/train.py --model lraspp    --iters 15000    # ~45 min
python src/infer.py                                    # 14 conditions x 2 models -> cache/stats_*.npz
python src/analyze.py                                  # results/results.json + figures
python src/examples.py                                 # results/figures/examples.png
```

```
src/data.py         VOC train_aug / val, Oxford-IIIT Pet as VOC classes, seeded corrupted evaluation sets
src/corruptions.py  motion blur, Gaussian noise, low light, JPEG (+ defocus blur, overexposure) at three severities
riskmask/control.py RiskControl: mean / per-object guarantees, Mondrian groups, abstention, save/load
riskmask/stats.py   object_stats, ObjectStats: per-object threshold curves and label-free features
riskmask/models.py  DeepLabV3-ResNet50 and LR-ASPP-MobileNetV3 (src/model.py re-exports them)
riskmask/cli.py     riskmask demo | calibrate | list
src/train.py        training
src/infer.py        per-object probability histograms (any threshold evaluable afterwards)
src/analyze.py      CRC, per-class CRC, per-object conformal; subgroups; shift; figures
src/examples.py     example masks
src/adaptive_study.py  part 2: size / confidence groups, leave-one-corruption-out, abstention
```

The earlier version of this repository (an FCN baseline) is still in the git history, and its weights are in the
`v1.0` release. They are not used here. Oxford-IIIT Pet appears here only as a shift test. The former stand-alone
pet-segmentation project is superseded by this one.

## References

* Angelopoulos, Bates, Fisch, Lei, Schuster. *Conformal Risk Control.* ICLR 2024 (arXiv 2022).
* Angelopoulos, Bates, Candès, Jordan, Lei. *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control.* 2021.
* Chen, Papandreou, Schroff, Adam. *Rethinking Atrous Convolution for Semantic Image Segmentation* (DeepLabV3). 2017.
* Howard et al. *Searching for MobileNetV3* (LR-ASPP). ICCV 2019.
* Everingham et al. *The PASCAL Visual Object Classes Challenge.* IJCV 2010. Hariharan et al. *Semantic Contours from Inverse Detectors* (SBD). ICCV 2011.
* Parkhi, Vedaldi, Zisserman, Jawahar. *Cats and Dogs* (Oxford-IIIT Pet). CVPR 2012.
* Vovk. *Conditional validity of inductive conformal predictors* (Mondrian conformal prediction). ACML 2012.
* Hendrycks, Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR 2019.

## Citation

If you use this code, please cite it (metadata in [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{kaveh2026_segmentation_risk_control,
  author  = {Kaveh, Hessam},
  title   = {riskmask: can a segmentation mask come with a guarantee?},
  year    = {2026},
  version = {2.0.0},
  doi     = {10.5281/zenodo.24465851},
  url     = {https://github.com/HessamKaveh/segmentation-risk-control},
  license = {MIT}
}
```

---

**Author:** Hessam Kaveh, Research Fellow, Italian Institute of Technology (IIT)

License: MIT
