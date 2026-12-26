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


def test_voc2007_xml_parser_and_horizontal_flip(tmp_path: Path):
    from dataset.voc2007 import append_horizontal_flips, parse_voc_xml

    xml_text = """<annotation>
      <size><width>200</width><height>100</height><depth>3</depth></size>
      <object>
        <name>person</name><difficult>0</difficult>
        <bndbox><xmin>11</xmin><ymin>21</ymin><xmax>51</xmax><ymax>81</ymax></bndbox>
      </object>
      <object>
        <name>dog</name><difficult>1</difficult>
        <bndbox><xmin>60</xmin><ymin>10</ymin><xmax>90</xmax><ymax>60</ymax></bndbox>
      </object>
      <object>
        <name>chair</name><difficult>0</difficult>
        <bndbox><xmin>5</xmin><ymin>5</ymin><xmax>40</xmax><ymax>40</ymax></bndbox>
      </object>
    </annotation>"""
    xml_path = tmp_path / "000001.xml"
    xml_path.write_text(xml_text, encoding="utf-8")

    ow, oh, boxes, cls_ids = parse_voc_xml(xml_path, {"person": 0, "car": 1, "dog": 2})
    assert (ow, oh) == (200, 100)
    assert cls_ids.tolist() == [0]
    assert np.allclose(boxes, [[10.0, 20.0, 50.0, 80.0]])

    # Horizontal flip mirrors valid box coordinates while keeping -1 padding intact.
    imgs = np.zeros((1, 100, 200, 3), dtype=np.float32)
    imgs[0, 20:80, 10:50, :] = 1.0
    pad_b = np.full((1, 3, 4), -1.0, dtype=np.float32)
    pad_b[0, 0] = boxes[0]
    pad_c = np.full((1, 3), -1, dtype=np.int32)
    pad_c[0, 0] = 0

    out_i, out_gb, out_gc, out_pb, out_pc = append_horizontal_flips(
        (imgs, [boxes], [cls_ids], pad_b, pad_c), image_size=(100, 200)
    )
    assert out_i.shape == (2, 100, 200, 3)
    assert np.allclose(out_gb[1], [[150.0, 20.0, 190.0, 80.0]])
    assert out_gc[1].tolist() == [0]
    assert np.allclose(out_pb[1, 0], [150.0, 20.0, 190.0, 80.0])
    assert np.all(out_pb[1, 1:] == -1.0) and np.all(out_pc[1, 1:] == -1)
    assert float(out_i[1, 50, 170, 0]) == 1.0 and float(out_i[1, 50, 30, 0]) == 0.0
