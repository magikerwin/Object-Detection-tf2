"""Unit tests for shared priors, GIoU loss, NMS, mAP, and TFRecord roundtrip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from algorithms.common.metrics import (
    bbox_iou_np,
    evaluate_detections,
    giou_loss,
    multiclass_nms,
)
from algorithms.common.utils import prior_box
from algorithms.retinanet.utils import get_encode_func
from dataset.synthetic import write_synthetic_tfrecord
from dataset.tfrecord import load_tfrecord_dataset


def test_prior_box_shapes():
    priors = prior_box((128, 128), [8, 16, 32], [[16, 16], [28, 28], [36, 36], [52, 52], [64, 64], [84, 84]])
    assert [tuple(p.shape) for p in priors] == [
        (16, 16, 2, 4),
        (8, 8, 2, 4),
        (4, 4, 2, 4),
    ]


def test_giou_loss_properties_and_gradients():
    b_true = tf.constant([[0.2, 0.2, 0.6, 0.6], [0.1, 0.1, 0.3, 0.3]], dtype=tf.float32)
    # Exact match -> GIoU loss == 0.
    assert np.allclose(giou_loss(b_true, b_true).numpy(), 0.0, atol=1e-5)

    # Disjoint box -> GIoU loss strictly > 1.0 (negative GIoU penalizes separation).
    b_far = tf.constant([[0.7, 0.7, 0.9, 0.9], [0.6, 0.6, 0.9, 0.9]], dtype=tf.float32)
    loss_far = giou_loss(b_true, b_far).numpy()
    assert np.all(loss_far > 1.0) and np.all(loss_far <= 2.0)

    # Non-zero finite gradients even for disjoint boxes!
    with tf.GradientTape() as tape:
        tape.watch(b_far)
        loss = tf.reduce_mean(giou_loss(b_true, b_far))
    grad = tape.gradient(loss, b_far).numpy()
    assert np.all(np.isfinite(grad)) and float(np.linalg.norm(grad)) > 0.0


def test_multiclass_nms_and_map_evaluation():
    boxes = np.array(
        [
            [0.10, 0.10, 0.40, 0.40],
            [0.11, 0.11, 0.41, 0.41],  # duplicate of box 0 (class 0)
            [0.10, 0.10, 0.40, 0.40],  # same location, different class 1 -> keep!
        ],
        dtype=np.float32,
    )
    scores = np.array([0.95, 0.80, 0.90], dtype=np.float32)
    classes = np.array([0, 0, 1], dtype=np.int32)

    rb, rs, rc = multiclass_nms(boxes, scores, classes, iou_thresh=0.5, score_thresh=0.1)
    assert rb.shape[0] == 2
    assert set(rc.tolist()) == {0, 1}

    gt_b = [np.array([[0.10, 0.10, 0.40, 0.40], [0.60, 0.60, 0.85, 0.85]], dtype=np.float32)]
    gt_c = [np.array([0, 1], dtype=np.int32)]
    pr_b = [np.array([[0.10, 0.10, 0.40, 0.40], [0.60, 0.60, 0.85, 0.85]], dtype=np.float32)]
    pr_s = [np.array([0.95, 0.92], dtype=np.float32)]
    pr_c = [np.array([0, 1], dtype=np.int32)]
    res = evaluate_detections(gt_b, gt_c, pr_b, pr_s, pr_c, num_classes=2)
    assert np.isclose(res["map_50"], 1.0)
    assert np.isclose(res["map_50_95"], 1.0)

    # High-score wrong-location false positive before the TP hurts precision -> AP = 0.5 for class 0.
    pr_b_dup = [np.vstack([pr_b[0], np.array([[0.70, 0.70, 0.90, 0.90]], dtype=np.float32)])]
    pr_s_dup = [np.array([0.95, 0.92, 0.99], dtype=np.float32)]
    pr_c_dup = [np.array([0, 1, 0], dtype=np.int32)]
    res_dup = evaluate_detections(gt_b, gt_c, pr_b_dup, pr_s_dup, pr_c_dup, num_classes=2)
    assert np.isclose(res_dup["map_50"], 0.75)
    assert bbox_iou_np(gt_b[0], gt_b[0])[0, 0] == 1.0


def test_tfrecord_roundtrip(tmp_path: Path):
    tfrec = write_synthetic_tfrecord(tmp_path / "syn.tfrecord", n_samples=8, image_size=(128, 128), seed=5)
    priors = prior_box((128, 128), [8, 16, 32], [[16, 16], [28, 28], [36, 36], [52, 52], [64, 64], [84, 84]])
    enc = get_encode_func((128, 128), priors, 0.45, 0.3)

    ds = load_tfrecord_dataset(
        str(tfrec), img_dims=(128, 128, 3), batch_size=4, shuffle=False, buffer_size=8,
        max_num_objects=4, encode_func=enc, repeat=False,
    )
    imgs, bboxes, classes, labels = next(iter(ds))
    assert imgs.shape == (4, 128, 128, 3)
    assert bboxes.shape == (4, 4, 4)
    assert classes.shape == (4, 4)
    assert labels.shape[0] == 4 and labels.shape[-1] == 5
    assert 0.0 <= float(tf.reduce_min(imgs)) and float(tf.reduce_max(imgs)) <= 1.0
