# <img src="assets/logo.svg" width="28" height="28" align="absmiddle" alt="Object-Detection-tf2" /> Single-Stage Object Detection in TensorFlow 2

[![CI](https://github.com/magikerwin/Object-Detection-tf2/actions/workflows/ci.yml/badge.svg)](https://github.com/magikerwin/Object-Detection-tf2/actions/workflows/ci.yml)
[**Interactive Lab →**](https://magikerwin.github.io/Object-Detection-tf2/?v=1) · [**Engineering Report →**](https://magikerwin.github.io/Object-Detection-tf2/?v=1#report)

> Unofficial TensorFlow 2.16+ / Keras 3 implementations of **RetinaNet** (anchor-based), **FCOS** (anchor-free), and **CornerNet-Lite** (paired keypoints) benchmarked on real **Pascal VOC 2007** photographs (`person`, `car`, `dog`) using the exact same frozen ImageNet `MobileNetV2(alpha=1.0)` + `FPN(64)` backbone.

### Implementation Status

- [x] [RetinaNet](./algorithms/retinanet/README.md) — Anchor-based IoU matching + multi-class alpha-Focal Loss
- [x] [FCOS](./algorithms/fcos/README.md) — Anchor-free `(l, t, r, b)` regression + center-ness + GIoU loss
- [x] [CornerNet-Lite](./algorithms/cornernet/README.md) — Stride-4 Corner Pooling + Gaussian Focal + 1-D pull/push embeddings

## Why Coarse mAP@50 Flips the Leaderboard on Real Photos

Evaluating only `mAP@50` on real **Pascal VOC 2007** photographs hides a dramatic localization reversal. On held-out photo **`val #001145`** below (dog plus three people in a cluttered kitchen; red rings mark bbox corners sitting over background outside non-rectangular silhouettes):

- **RetinaNet** dominates coarse **`mAP@50` (47.9%)**—**+5.3 pts** over FCOS and **+14.5 pts** over CornerNet-Lite—because 18 multi-aspect (`1:1`, `1:2`, `2:1`) anchors capture tall `person` and wide `car` priors cleanly at `160×160`. Yet it drops sharply to **`8.2% mAP@75`** (`16.8% mAP@50:95`) due to coarse stride 8–32 anchor offsets.
- **FCOS** achieves the **highest `Recall@50` (70.3%)** without anchor tuning and edges RetinaNet at `mAP@75` (`8.4%` vs. `8.2%`) via GIoU loss and predicted center-ness (cyan overlay), trailing on `person` AP (`0.2725` vs. `0.3573`) when overlapping people share center cells.
- **CornerNet-Lite** ranks third on `mAP@50` (`33.4%`)—notice on **`val #001145`** how both `dog 0.26` predictions share top-left corner `(0.004, 0.512)` and both `pers` boxes share `(0.313, 0.004)`—**yet completely flips the tight-localization leaderboard**: stride-4 (`40×40`) Corner Pooling + sub-pixel offsets achieve **`17.1% mAP@75` (2.08× RetinaNet!)** and the **#1 `mAP@50:95` (`17.6%`)**.

![Three detection paradigms on the same Pascal VOC 2007 photo](./assets/detection_paradigms.png)

## Shared-Backbone Pascal VOC 2007 Benchmark

Measured on **Pascal VOC 2007** (`person`, `car`, `dog`) using identical frozen ImageNet **`MobileNetV2(alpha=1.0)` + `FPN(64)`** features pre-extracted once at `160×160×3`, `train = 800` balanced real photos (horizontal flips → `1,600` training views, retaining 100% of VOC 2007 `train` `dog` and `car` scenes), official disjoint `val = 240` photos, `epochs = 18`, `batch_size = 32`, `Adam(lr = 0.002, CosineDecay)`, `seed = 42`. Synthetic geometric shapes (`cfg/toy.yaml`) are retained strictly for fast offline CI smoke tests. Raw metrics, loss curves, and scene heatmaps live in [`assets/benchmark_results.json`](./assets/benchmark_results.json).

![Shared-backbone Pascal VOC 2007 accuracy, latency, and convergence](./assets/benchmark_comparison.png)

| Detector | Paradigm | mAP@50 | mAP@75 | mAP@50:95 | Recall@50 | Person AP@50 | Car AP@50 | Dog AP@50 | Params | Infer ms/img |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [**RetinaNet**](./algorithms/retinanet/README.md) | Anchor-Based | **0.4787** | 0.0824 | 0.1676 | 0.6857 | **0.3573** | **0.4696** | **0.6091** | 2,635,646 | **32.95** |
| [FCOS](./algorithms/fcos/README.md) | Anchor-Free | 0.4254 | 0.0844 | 0.1465 | **0.7028** | 0.2725 | 0.4511 | 0.5526 | **2,632,283** | 35.08 |
| [CornerNet-Lite](./algorithms/cornernet/README.md) | Paired Keypoints | 0.3340 | **0.1713** | **0.1761** | 0.5844 | 0.1939 | 0.3120 | 0.4960 | 2,675,660 | 42.92 |

## Architecture and Formulations

```text
Shared Front-End (inputs float32 [0, 1] -> Rescaling 2x - 1 -> [-1, 1])
  MobileNetV2(alpha=1.0, ImageNet, frozen BN)
    ├── block_6_expand_relu  (stride  8, P3) ──┐
    ├── block_13_expand_relu (stride 16, P4) ──┼──► Top-Down FPN(64)
    └── out_relu             (stride 32, P5) ──┘

1. RetinaNet (Anchor-Based, 6 multi-aspect anchors/level, 18 total)
   FL(p_t) = -alpha_t · (1 - p_t)^gamma · log(p_t)       (alpha = 0.25, gamma = 2.0)
   L       = (2 · ∑ SmoothL1_pos + ∑ FL_valid) / max(N_pos, 1) + L2

2. FCOS (Anchor-Free, 1 prediction/cell)
   centerness = sqrt( (min(l, r) / max(l, r)) · (min(t, b) / max(t, b)) )
   L          = L_focal / max(N_pos, 1) + 2.0 · weighted_GIoU(gt, pred) + L_bce_ctr / max(N_pos, 1) + L2

3. CornerNet-Lite (Stride-4 Upsampled P3, Corner Pooling)
   TL(y, x) = max_{k >= x} top_feat(y, k) + max_{m >= y} left_feat(m, x)
   BR(y, x) = max_{k <= x} bot_feat(y, k) + max_{m <= y} right_feat(m, x)
   L        = L_gauss_focal + L_offset + 0.1 · (L_pull + L_push) + L2
```

## 2021 Bugs Fixed and Engineering Lessons

- **`train.py` crashed on import and unpacking:** Imported missing `modules.utils` (renamed to `dataset.utils`), omitted `encode_func` in `load_dataset(cfg)`, unpacked 2 items instead of 3, and had no training loop or mAP evaluator. Rebuilt into a runnable CLI supporting `--algo retinanet|fcos|cornernet` and both `voc2007` and `synthetic` configs.
- **RetinaNet `H/W` coordinate swap:** `algorithms/retinanet/utils.py` divided `x` by height (`input_size[0]`) and `y` by width (`input_size[1]`). Fixed and verified with a non-square `(96, 128)` regression test in `tests/test_detectors.py`.
- **`-1` dummy box leakage & empty-image `NaN`s:** `dataset/tfrecord.py` padded boxes with `-1` before calling `encode_func`, and `losses.py` divided by `num_pos` without guarding `num_pos == 0`. Dummy boxes are now filtered before IoU matching and losses normalize by `max(N_pos, 1)`.
- **Single-class Focal Loss & missing prior init:** Generalized `losses.py` from hardcoded `num_classes = 1` to arbitrary multi-class one-hot Focal Loss (`alpha = 0.25, gamma = 2.0`) and added `pi = 0.01` foreground bias initialization (`-log((1 - pi) / pi)`) on all classification and corner heatmap heads.
- **Fragile MobileNetV2 indices & BatchNorm corruption:** Replaced hardcoded layer indices `54, 116, 143` with canonical names (`block_6_expand_relu`, `block_13_expand_relu`, `out_relu`), added internal `[-1, 1]` rescaling, Keras 3 `ResizeToMatch` FPN upsampling, frozen ImageNet `BatchNormalization` stats, configurable `backbone_alpha` / `fpn_channels`, and reusable `head_model` submodels for fast cached frozen-backbone training.
- **Safe YAML & modern `tf.data`:** Switched `yaml.load(..., Loader=yaml.Loader)` to `yaml.safe_load` and `tf.data.experimental.AUTOTUNE` to `tf.data.AUTOTUNE`, plus fixed `getRetinaNetModel`'s default name (previously `'FCOSModel'`).
- **Statically unrolled `O(log W)` differentiable Corner Pooling:** Implemented Hillis-Steele doubling prefix max inside `TopLeftCornerPool` / `BottomRightCornerPool` with static-shape unrolling (and `tf.while_loop` fallback for dynamic shapes) so empty bounding-box corners aggregate edge maxima in `ceil(log2(W))` parallel tensor ops.

## Project Structure

```text
Object-Detection-tf2/
├── algorithms/
│   ├── common/
│   │   ├── networks.py       # Named MobileNetV2(alpha) + Keras 3 FPN + focal-init heads
│   │   ├── metrics.py        # IoU, differentiable GIoU loss, multi-class NMS, mAP@50/75/50:95
│   │   └── utils.py          # Multi-scale prior_box generator & tensor IoU
│   ├── retinanet/            # Anchor-based detector (fixed H/W, -1 mask, alpha-Focal)
│   ├── fcos/                 # Anchor-free detector (LearnableScale, center-ness, GIoU)
│   └── cornernet/            # CornerNet-Lite (unrolled O(log W) Corner Pool, Gaussian Focal, pull/push)
├── dataset/
│   ├── voc2007.py            # Pascal VOC 2007 downloader, XML parser, balanced loader & hflip
│   ├── synthetic.py          # Offline 3-class shape generator + TFRecord writer (for CI/tests)
│   ├── tfrecord.py           # Fixed WIDER FACE / multi-class TFRecord pipeline
│   ├── augment.py            # Horizontal/vertical box-safe flips
│   └── utils.py              # yaml.safe_load config loader
├── tools/
│   ├── benchmark.py          # Shared-backbone VOC 2007 / synthetic benchmark & stage cache
│   └── create_tfrecord.py    # WIDER FACE TFRecord builder
├── tests/                    # 9 unit, XML/flip, H/W, CornerPool, empty-scene & convergence tests
├── cfg/
│   ├── voc2007.yaml          # Default Pascal VOC 2007 real-photo benchmark config
│   └── toy.yaml              # Fast synthetic shape config for offline checks
├── assets/                   # logo.svg, benchmark_results.json, 2x PNG figures & HTML sources
└── train.py                  # Runnable end-to-end training, checkpoint resume & mAP CLI
```

## Quick Start

### Install and Run Tests

```bash
pip install "tensorflow-cpu>=2.16" "numpy>=1.26" "pyyaml>=6.0" "matplotlib>=3.8" "pillow>=10.0" "rich>=13.0" "absl-py>=2.0" "pytest>=8.0"
pip install --no-deps -e .
pytest -v
```

### Train on Pascal VOC 2007 Real Photos

```bash
python train.py --cfg_path ./cfg/voc2007.yaml --algo retinanet --epochs 18
python train.py --cfg_path ./cfg/voc2007.yaml --algo fcos --epochs 18
python train.py --cfg_path ./cfg/voc2007.yaml --algo cornernet --epochs 18
```

The loader downloads and caches Pascal VOC 2007 once outside the repository at `~/.cache/object_detection_tf2/voc2007`.

### Reproduce the Shared-Backbone Benchmark

```bash
python -m tools.benchmark --dataset voc2007 --output-json assets/benchmark_results.json
```

For fast offline smoke tests without downloading Pascal VOC 2007, pass `--dataset synthetic --backbone-weights none` (or `--cfg_path ./cfg/toy.yaml` to `train.py`).

## References

- Everingham et al. (2010), *The PASCAL Visual Object Classes (VOC) Challenge*, IJCV 2010.
- Lin et al. (2017), *Focal Loss for Dense Object Detection (RetinaNet)*, ICCV 2017.
- Tian et al. (2019), *FCOS: Fully Convolutional One-Stage Object Detection*, ICCV 2019.
- Law & Deng (2018), *CornerNet: Detecting Objects as Paired Keypoints*, ECCV 2018.
- Rezatofighi et al. (2019), *Generalized Intersection over Union (GIoU)*, CVPR 2019.

## License

Licensed under the [MIT License](./LICENSE).