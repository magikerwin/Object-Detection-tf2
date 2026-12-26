# RetinaNet (Anchor-Based One-Stage Detector)

Unofficial TensorFlow 2.16+ / Keras 3 implementation of [Lin et al. (ICCV 2017)](https://arxiv.org/abs/1708.02002) running on the shared `MobileNetV2(alpha=1.0)` + `FPN(64)` backbone (`P3/8`, `P4/16`, `P5/32`) on Pascal VOC 2007 (`person`, `car`, `dog`).

## Key Mechanism

```text
1. Multi-scale multi-aspect anchor matching (IoU >= 0.45 positive, [0.30, 0.45) ignore)
   tx = (cx_gt - cx_a),  ty = (cy_gt - cy_a)
   tw = log(w_gt / w_a), th = log(h_gt / h_a)

2. Multi-class alpha-balanced Focal Loss (alpha = 0.25, gamma = 2.0)
   p_t = y · p + (1 - y) · (1 - p)
   FL  = -alpha_t · (1 - p_t)^gamma · log(max(p_t, 1e-7))

3. Normalization by positive anchors (zero-positive safe) + active L2
   L = (2 · ∑ SmoothL1_pos + ∑ FL_valid) / max(N_pos, 1) + L2
```

## 2021 Bugs Fixed

- Fixed `H/W` normalization swap in `algorithms/retinanet/utils.py` (`x` now divides by `W`, `y` by `H`).
- Filtered `-1` padded dummy boxes before IoU bipartite matching and added empty-scene all-background target handling.
- Generalized `algorithms/retinanet/losses.py` from hardcoded `num_classes = 1` to arbitrary multi-class one-hot Focal Loss with `alpha = 0.25`, `pi = 0.01` foreground bias init (`-log((1 - 0.01) / 0.01) ≈ -4.595`), and `max(N_pos, 1)` normalization.
- Fixed `getRetinaNetModel` default name (`RetinaNetModel`, previously `'FCOSModel'`) and properly forwarded `weights_decay`.

## Run

```bash
python train.py --cfg_path ./cfg/voc2007.yaml --algo retinanet --epochs 18
```

Use `--cfg_path ./cfg/toy.yaml --backbone_weights none` for fast offline synthetic smoke runs.
