# CornerNet-Lite (Paired Keypoint Detector)

Unofficial TensorFlow 2.16+ / Keras 3 implementation of [Law & Deng (ECCV 2018), "CornerNet: Detecting Objects as Paired Keypoints"](https://arxiv.org/abs/1808.01244), adapted to share the exact same `MobileNetV2(alpha=1.0)` + `FPN(64)` backbone (upsampled 2× from `P3` to stride 4) on Pascal VOC 2007 (`person`, `car`, `dog`).

My Slide: [Google Slide](https://docs.google.com/presentation/d/1kgDJKf9YVrcqI2nLHaoO2QCfR-UYsQh0dMG6Izc-tPA/edit?usp=sharing)

## Key Mechanism

For people, dogs, or irregular silhouettes, the top-left and bottom-right corners of the bounding box sit over **empty background**. CornerNet introduces directional **Corner Pooling** to project edge evidence into those empty corners via statically unrolled `O(log W)` differentiable prefix maxima (with `tf.while_loop` fallback for dynamic shapes):

```text
1. Top-Left & Bottom-Right Corner Pooling
   TL(y, x) = max_{k >= x} top_feat(y, k) + max_{m >= y} left_feat(m, x)
   BR(y, x) = max_{k <= x} bot_feat(y, k) + max_{m <= y} right_feat(m, x)

2. Penalty-reduced Gaussian Focal Loss (alpha = 2, beta = 4)
   pos: -(1 - p)^alpha · log(p)
   neg: -(1 - y_gauss)^beta · p^alpha · log(1 - p)

3. 1-D Associative Embedding Pull / Push (margin = 1.0)
   e_mean = 0.5 · (e_tl + e_br)
   L_pull = mean((e_tl - e_mean)² + (e_br - e_mean)²)
   L_push = mean_{i != j}(max(0, 1.0 - |e_mean_i - e_mean_j|))
```

At inference, 3×3 max-pool peak NMS extracts top-K top-left and bottom-right corners per class, rejects inverted pairs (`x_br <= x_tl + 0.03`), and scores valid pairs by `0.5 · (s_tl + s_br) · exp(-0.5 · |e_tl - e_br|)`.

## Run

```bash
python train.py --cfg_path ./cfg/voc2007.yaml --algo cornernet --epochs 18
```

Use `--cfg_path ./cfg/toy.yaml --backbone_weights none` for fast offline synthetic smoke runs.