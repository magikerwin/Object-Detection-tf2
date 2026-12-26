# <img src="assets/logo.svg" width="28" height="28" align="absmiddle" alt="Object-Detection-tf2" /> Single-Stage Object Detection in TensorFlow 2

[![CI](https://github.com/magikerwin/Object-Detection-tf2/actions/workflows/ci.yml/badge.svg)](https://github.com/magikerwin/Object-Detection-tf2/actions/workflows/ci.yml)

> Unofficial TensorFlow 2.16+ / Keras 3 implementations of **RetinaNet** (anchor-based), **FCOS** (anchor-free), and **CornerNet-Lite** (paired keypoints) running on the exact same frozen ImageNet `MobileNetV2(alpha=0.35)` + `FPN` backbone and multi-scale benchmark split.

### Implementation Status

- [x] [RetinaNet](./algorithms/retinanet/README.md) — Anchor-based IoU matching + multi-class alpha-Focal Loss
- [x] [FCOS](./algorithms/fcos/README.md) — Anchor-free `(l, t, r, b)` regression + center-ness + GIoU loss
- [x] [CornerNet-Lite](./algorithms/cornernet/README.md) — Stride-4 Corner Pooling + Gaussian Focal + 1-D pull/push embeddings

## Why Three Paradigms Disagree on Tight Boxes and Nearby Objects

Coarse detection (`mAP@50`) hides how differently one-stage detectors fail. On the shared **MobileNetV2 + FPN** test scene **#14** below (two adjacent triangles plus a circle and rectangle), red rings mark the **empty top-left and top-right bounding-box corners** of each triangle sitting over plain background:

- **RetinaNet** achieves **97.8% mAP@50**, yet falls to **80.3% mAP@75** (`66.9% mAP@50:95`) because Smooth-L1 offsets regress against rigid anchor priors rather than optimizing IoU directly.
- **FCOS** reaches **98.1% mAP@50** and lifts tight localization to **86.9% mAP@75** (**74.5% mAP@50:95**, **+7.7 pts** over RetinaNet) using GIoU loss and predicted center-ness (cyan overlay).
- **CornerNet-Lite** scores **78.1% mAP@50** on this 640-image budget—watch scene **#14** catch a classic **cross-object pairing error** linking the left triangle's top-left corner with the right triangle's bottom-right corner—yet achieves **72.1% mAP@75** (**92.3% of its mAP@50!**) and **65.7% mAP@50:95**, nearly tying RetinaNet on tight IoU whenever a pair matches.

![Three detection paradigms on the same MobileNetV2 + FPN test scene](./assets/detection_paradigms.png)

## Shared-Backbone Benchmark

Measured with identical frozen ImageNet **`MobileNetV2(alpha=0.35)` + `FPN(64)`**, `input_shape = (128, 128, 3)`, `train = 640`, `val = 160` (`circle`, `rectangle`, `triangle` spanning `P3/8`, `P4/16`, `P5/32` scales), `epochs = 20`, `batch_size = 16`, `Adam(lr = 0.002)`, `seed = 42`. Full raw metrics, loss histories, and scene heatmaps are stored in [`assets/benchmark_results.json`](./assets/benchmark_results.json).

![Shared-backbone accuracy, latency, and normalized training loss curves](./assets/benchmark_comparison.png)

| Detector | Paradigm | mAP@50 | mAP@75 | mAP@50:95 | Recall@50 | Circle AP@50 | Rect AP@50 | Tri AP@50 | Params | Infer ms/img |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RetinaNet](./algorithms/retinanet/README.md) | Anchor-Based | 0.9783 | 0.8026 | 0.6686 | **0.9948** | **0.9990** | 0.9570 | 0.9788 | 754,378 | 32.67 |
| [**FCOS**](./algorithms/fcos/README.md) | Anchor-Free | **0.9813** | **0.8692** | **0.7453** | **0.9948** | 0.9946 | **0.9664** | **0.9829** | **753,787** | **32.37** |
| [CornerNet-Lite](./algorithms/cornernet/README.md) | Paired Keypoints | 0.7813 | 0.7211 | 0.6569 | 0.8704 | 0.8155 | 0.7469 | 0.7814 | 797,164 | 34.30 |

## Architecture and Formulations

```text
Shared Front-End (inputs float32 [0, 1] -> Rescaling 2x - 1 -> [-1, 1])
  MobileNetV2(alpha=0.35, ImageNet, frozen BN)
    ├── block_6_expand_relu  (stride  8, P3) ──┐
    ├── block_13_expand_relu (stride 16, P4) ──┼──► Top-Down FPN(64)
    └── out_relu             (stride 32, P5) ──┘

1. RetinaNet (Anchor-Based, 2 anchors/cell)
   FL(p_t) = -alpha_t · (1 - p_t)^gamma · log(p_t)       (alpha = 0.25, gamma = 2.0)
   L       = (∑ FL_valid + ∑ SmoothL1_pos) / max(N_pos, 1)

2. FCOS (Anchor-Free, 1 prediction/cell)
   centerness = sqrt( (min(l, r) / max(l, r)) · (min(t, b) / max(t, b)) )
   L          = L_focal / max(N_pos, 1) + 2.0 · weighted_GIoU(gt, pred) + L_bce_ctr / max(N_pos, 1)

3. CornerNet-Lite (Stride-4 Upsampled P3, Corner Pooling)
   TL(y, x) = max_{k >= x} top_feat(y, k) + max_{m >= y} left_feat(m, x)
   BR(y, x) = max_{k <= x} bot_feat(y, k) + max_{m <= y} right_feat(m, x)
   L        = L_gauss_focal + L_offset + 0.1 · (L_pull + L_push)
```

## 2021 Bugs Fixed and Engineering Lessons

- **`train.py` crashed on import and unpacking:** Imported missing `modules.utils` (renamed to `dataset.utils`), omitted `encode_func` in `load_dataset(cfg)`, unpacked 2 items instead of 3, and had no training loop or mAP evaluator. Rebuilt into a runnable CLI supporting `--algo retinanet|fcos|cornernet`.
- **RetinaNet `H/W` coordinate swap:** `algorithms/retinanet/utils.py` divided `x` by height (`input_size[0]`) and `y` by width (`input_size[1]`). Fixed and verified with a non-square `(96, 128)` regression test in `tests/test_detectors.py`.
- **`-1` dummy box leakage & empty-image `NaN`s:** `dataset/tfrecord.py` padded boxes with `-1` before calling `encode_func`, and `losses.py` divided by `num_pos` without guarding `num_pos == 0`. Dummy boxes are now filtered before IoU matching and losses normalize by `max(N_pos, 1)`.
- **Single-class Focal Loss & missing prior init:** Generalized `losses.py` from hardcoded `num_classes = 1` to arbitrary multi-class one-hot Focal Loss (`alpha = 0.25, gamma = 2.0`) and added `pi = 0.01` foreground bias initialization (`-log((1 - pi) / pi)`) on all classification and corner heatmap heads.
- **Fragile MobileNetV2 indices & BatchNorm corruption:** Replaced hardcoded layer indices `54, 116, 143` with canonical names (`block_6_expand_relu`, `block_13_expand_relu`, `out_relu`), added internal `[-1, 1]` rescaling, replaced raw `tf.image.resize` inside FPN with Keras 3 `ResizeToMatch`, and froze backbone `BatchNormalization` running statistics when using ImageNet weights.
- **Safe YAML & modern `tf.data`:** Switched `yaml.load(..., Loader=yaml.Loader)` to `yaml.safe_load` and `tf.data.experimental.AUTOTUNE` to `tf.data.AUTOTUNE`, plus fixed `getRetinaNetModel`'s default name (previously `'FCOSModel'`).
- **CornerNet `O(log W)` differentiable Corner Pooling:** Implemented Hillis-Steele doubling prefix max inside `TopLeftCornerPool` / `BottomRightCornerPool` so empty bounding-box corners (like triangles) aggregate top/left and bottom/right edge maxima in `ceil(log2(W))` parallel tensor ops.

## Project Structure

```text
Object-Detection-tf2/
├── algorithms/
│   ├── common/
│   │   ├── networks.py       # Named MobileNetV2 + Keras 3 FPN + focal-init heads
│   │   ├── metrics.py        # IoU, differentiable GIoU loss, multi-class NMS, mAP@50/75/50:95
│   │   └── utils.py          # Multi-scale prior_box generator & tensor IoU
│   ├── retinanet/            # Anchor-based detector (fixed H/W, -1 mask, alpha-Focal)
│   ├── fcos/                 # Anchor-free detector (LearnableScale, center-ness, GIoU)
│   └── cornernet/            # CornerNet-Lite (O(log W) Corner Pool, Gaussian Focal, pull/push)
├── dataset/
│   ├── synthetic.py          # Deterministic 3-class multi-scale shape generator + TFRecord writer
│   ├── tfrecord.py           # Fixed WIDER FACE / multi-class TFRecord pipeline
│   ├── augment.py            # Horizontal/vertical box-safe flips
│   └── utils.py              # yaml.safe_load config loader
├── tools/
│   ├── benchmark.py          # Shared-backbone 3-detector benchmark & JSON exporter
│   └── create_tfrecord.py    # WIDER FACE TFRecord builder
├── tests/                    # Unit, non-square H/W, CornerPool, empty-scene & convergence tests
├── cfg/toy.yaml              # Default 3-class multi-scale training config
├── assets/                   # logo.svg, benchmark_results.json, 2x PNG figures & HTML sources
└── train.py                  # Runnable end-to-end training & mAP CLI
```

## Quick Start

### Install and Run Tests

```bash
pip install "tensorflow-cpu>=2.16" "numpy>=1.26" "pyyaml>=6.0" "matplotlib>=3.8" "pillow>=10.0" "rich>=13.0" "absl-py>=2.0" "pytest>=8.0"
pip install --no-deps -e .
pytest -v
```

### Train Any Detector from the CLI

```bash
python train.py --cfg_path ./cfg/toy.yaml --algo retinanet --epochs 10
python train.py --cfg_path ./cfg/toy.yaml --algo fcos --epochs 10
python train.py --cfg_path ./cfg/toy.yaml --algo cornernet --epochs 10
```

### Reproduce the Shared-Backbone Benchmark

```bash
python -m tools.benchmark --train-samples 640 --test-samples 160 --epochs 20 --output-json assets/benchmark_results.json
```

Use `--backbone-weights none` for fast offline CI smoke runs.

## References

- Lin et al. (2017), *Focal Loss for Dense Object Detection (RetinaNet)*, ICCV 2017.
- Tian et al. (2019), *FCOS: Fully Convolutional One-Stage Object Detection*, ICCV 2019.
- Law & Deng (2018), *CornerNet: Detecting Objects as Paired Keypoints*, ECCV 2018.
- Rezatofighi et al. (2019), *Generalized Intersection over Union (GIoU)*, CVPR 2019.

## License

Licensed under the [MIT License](./LICENSE).