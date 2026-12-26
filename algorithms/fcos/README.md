# FCOS (Anchor-Free Per-Pixel Detector)

Unofficial TensorFlow 2.16+ / Keras 3 implementation of [Tian et al. (ICCV 2019), "FCOS: Fully Convolutional One-Stage Object Detection"](https://arxiv.org/abs/1904.01355), sharing the exact same `MobileNetV2(alpha=1.0)` + `FPN(64)` backbone (`P3/8`, `P4/16`, `P5/32`) on Pascal VOC 2007 (`person`, `car`, `dog`).

## Key Mechanism

Eliminates anchor box tuning and IoU threshold heuristics by directly regressing normalized distances `(l, t, r, b)` from every foreground pixel center `(cx, cy)` to the bounding-box edges:

```text
1. Distance regression (softplus with per-level LearnableScale)
   x_min = cx - l,  y_min = cy - t,  x_max = cx + r,  y_max = cy + b

2. Center-ness target (suppresses low-quality off-center detections)
   centerness = sqrt( (min(l, r) / max(l, r)) · (min(t, b) / max(t, b)) )

3. Combined loss
   L = L_focal / max(N_pos, 1) + 2.0 · (∑ centerness · (1 - GIoU)) / max(∑ centerness, 1) + L_bce_ctr / max(N_pos, 1) + L2

4. Inference score
   score = sqrt(p_cls · centerness_pred)
```

Overlapping boxes at the same pyramid cell are resolved by **minimum box area**; VOC 2007 object scales route across FPN levels (`P3 <= 0.16`, `P4 ∈ (0.16, 0.34]`, `P5 > 0.34`).

## Run

```bash
python train.py --cfg_path ./cfg/voc2007.yaml --algo fcos --epochs 18
```

Use `--cfg_path ./cfg/toy.yaml --backbone_weights none` for fast offline synthetic smoke runs.