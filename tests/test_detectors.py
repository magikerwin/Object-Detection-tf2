"""Unit and geometric property tests for RetinaNet, FCOS, and CornerNet-Lite."""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from algorithms.common.utils import prior_box
from algorithms.cornernet.losses import associative_embedding_loss, gaussian_focal_loss, get_cornernet_losses
from algorithms.cornernet.model import TopLeftCornerPool, getCornerNetModel
from algorithms.cornernet.utils import encode_cornernet_batch, gaussian_2d
from algorithms.fcos.losses import get_fcos_losses
from algorithms.fcos.model import getFCOSModel
from algorithms.fcos.utils import encode_fcos_batch
from algorithms.retinanet.losses import get_losses as get_retinanet_losses
from algorithms.retinanet.model import getRetinaNetModel
from algorithms.retinanet.utils import decode as decode_retinanet, get_encode_func


def test_retinanet_nonsquare_hw_and_padded_empty_scene():
    # Non-square (H=96, W=128) catches any H/W coordinate swap bug immediately.
    img_hw = (96, 128)
    priors = prior_box(img_hw, [8, 16, 32], [[16, 16], [28, 28], [36, 36], [52, 52], [64, 64], [84, 84]])
    enc = get_encode_func(img_hw, priors, match_thresh=0.45, ignore_thresh=0.3)

    # One valid box near right edge (x in [96, 124] -> normalized [0.75, 0.96875]) plus -1 dummies.
    boxes = tf.constant([[96.0, 24.0, 124.0, 48.0], [-1.0, -1.0, -1.0, -1.0]], dtype=tf.float32)
    classes = tf.constant([2, -1], dtype=tf.int32)
    tgt = enc(boxes, classes).numpy()

    pos_idx = np.flatnonzero(tgt[:, 0] > 0)
    assert pos_idx.size >= 1
    assert np.all(tgt[pos_idx, 0] == 3.0)  # class 2 -> target id 3

    # Verify round-trip decoding matches normalized x in [0.75, 0.96875], y in [0.25, 0.50].
    fake_cls = np.zeros((tgt.shape[0], 3), dtype=np.float32)
    fake_cls[pos_idx, 2] = 0.99
    fake_preds = np.concatenate([fake_cls, tgt[:, 1:]], axis=-1)
    dec_boxes, _ = decode_retinanet(tf.constant(fake_preds), priors, num_classes=3)
    matched_box = dec_boxes.numpy()[pos_idx[0]]
    assert np.allclose(matched_box, [96 / 128, 24 / 96, 124 / 128, 48 / 96], atol=1e-3)

    # Empty scene with only -1 dummy boxes -> finite 0.0 loc loss and non-NaN focal loss.
    empty_tgt = enc(tf.fill([4, 4], -1.0), tf.fill([4], -1))
    assert float(tf.reduce_max(empty_tgt[:, 0])) == 0.0
    model = getRetinaNetModel((96, 128, 3), num_anchors=2, num_classes=3, backbone_weights=None)
    preds = model(tf.zeros((1, 96, 128, 3)), training=False)
    l_loc, l_cls = get_retinanet_losses(empty_tgt[tf.newaxis, ...], preds, num_classes=3)
    assert float(l_loc) == 0.0 and np.isfinite(float(l_cls))


def test_fcos_centerness_peak_and_smallest_area_tiebreak():
    # Nested boxes: small class 1 inside large class 0.
    gt_boxes = [np.array([[16, 16, 112, 112], [48, 48, 80, 80]], dtype=np.float32)]
    gt_cls = [np.array([0, 1], dtype=np.int32)]
    targets = encode_fcos_batch(gt_boxes, gt_cls, (128, 128), strides=(8, 16, 32))

    # P3/8 cell (y=7, x=7) sits at (60, 60) inside [48,48,80,80]: l=t=12, r=b=20 -> ctr = 12/20 = 0.60.
    p3 = targets[0][0]
    assert int(p3[7, 7, 0]) == 2
    assert np.isclose(float(p3[7, 7, 5]), 0.60, atol=1e-4)

    model = getFCOSModel((128, 128, 3), num_classes=3, backbone_weights=None)
    preds = model(tf.zeros((1, 128, 128, 3)), training=False)
    l_cls, l_giou, l_ctr = get_fcos_losses(targets, preds, num_classes=3, input_size=(128, 128))
    assert all(np.isfinite(float(v)) for v in (l_cls, l_giou, l_ctr))


def test_cornernet_pool_empty_corner_property_and_losses():
    # Place top-edge peak at (y=4, x=12)=5.0 and left-edge peak at (y=10, x=4)=7.0;
    # empty corner (y=4, x=4) starts at 0.0 and MUST receive 5.0 + 7.0 = 12.0!
    feat = np.zeros((1, 16, 16, 1), dtype=np.float32)
    feat[0, 4, 12, 0] = 5.0
    feat[0, 10, 4, 0] = 7.0
    pooled = TopLeftCornerPool()(tf.constant(feat)).numpy()
    assert np.isclose(pooled[0, 4, 4, 0], 12.0, atol=1e-5)

    g = gaussian_2d(16, 16, cy=5, cx=6, sigma=1.2)
    assert np.isclose(g[5, 6], 1.0, atol=1e-6)

    # Pull/push embedding loss sanity: separated object means -> push == 0; identical -> pull == 0.
    e_tl = tf.constant([[0.0, 2.0]], dtype=tf.float32)
    e_br = tf.constant([[0.0, 2.0]], dtype=tf.float32)
    mask = tf.constant([[1.0, 1.0]], dtype=tf.float32)
    pull, push = associative_embedding_loss(e_tl, e_br, mask, margin=1.0)
    assert np.isclose(float(pull), 0.0, atol=1e-6)
    assert np.isclose(float(push), 0.0, atol=1e-6)

    # Full CornerNet loss smoke check.
    gt_b = [np.array([[16, 20, 64, 72]], dtype=np.float32)]
    gt_c = [np.array([2], dtype=np.int32)]
    tgt = encode_cornernet_batch(gt_b, gt_c, (128, 128), num_classes=3, stride=4, max_objects=4)
    assert np.isclose(float(tgt["tl_hm"].max()), 1.0)
    # Penalty-reduced focal loss vanishes on exact binary peak targets and beats uniform 0.5 on soft Gaussians.
    peak_bin = (tgt["tl_hm"] == 1.0).astype(np.float32)
    assert np.isclose(float(gaussian_focal_loss(peak_bin, peak_bin)), 0.0, atol=1e-4)
    loss_self = float(gaussian_focal_loss(tgt["tl_hm"], tgt["tl_hm"]))
    loss_half = float(gaussian_focal_loss(tgt["tl_hm"], np.full_like(tgt["tl_hm"], 0.5)))
    assert loss_self < loss_half

    cn = getCornerNetModel((128, 128, 3), num_classes=3, backbone_weights=None)
    tl_o, br_o = cn(tf.zeros((1, 128, 128, 3)), training=False)
    losses = get_cornernet_losses(tgt, tl_o, br_o, num_classes=3)
    assert all(np.isfinite(float(v)) for v in losses)
