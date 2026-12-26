"""RetinaNet anchor target encoding and box decoding utilities."""

from __future__ import annotations

import tensorflow as tf

from algorithms.common.utils import _iou, prior_to_box


def _encode_bbox(matched: tf.Tensor, priors: tf.Tensor) -> tf.Tensor:
    """Encode (xmin, ymin, xmax, ymax) targets relative to normalized priors (cx, cy, w, h)."""
    g_cxcy = (matched[:, :2] + matched[:, 2:]) * 0.5 - priors[:, :2]
    g_wh = tf.maximum(matched[:, 2:] - matched[:, :2], 1e-6) / tf.maximum(priors[:, 2:], 1e-6)
    g_wh = tf.math.log(tf.maximum(g_wh, 1e-6))
    return tf.concat([g_cxcy, g_wh], axis=-1)


def _decode_bbox(pred: tf.Tensor, priors: tf.Tensor) -> tf.Tensor:
    """Decode (dx, dy, log_dw, log_dh) deltas back to normalized (xmin, ymin, xmax, ymax)."""
    cxcy = priors[..., :2] + pred[..., :2]
    delta_wh = tf.clip_by_value(pred[..., 2:], -6.0, 6.0)
    wh = priors[..., 2:] * tf.math.exp(delta_wh)
    return tf.concat([cxcy - wh * 0.5, cxcy + wh * 0.5], axis=-1)


def get_encode_func(
    input_size: tuple[int, int] | list[int],
    priors: list[tf.Tensor],
    match_thresh: float = 0.45,
    ignore_thresh: float = 0.3,
):
    """Return a TF-compatible encoder mapping pixel boxes + classes to anchor targets.

    Fixes two critical 2021 bugs:
    1. Normalizes x coordinates by width (``input_size[1]``) and y by height
       (``input_size[0]``) instead of swapping H and W.
    2. Filters out ``-1`` padded/degenerate boxes before IoU matching and returns
       safe all-background targets when an image contains zero valid objects.

    Output tensor has shape ``[num_priors, 5]``: ``[class_target, dx, dy, dw, dh]``
    where ``class_target`` is ``0`` for background, ``-1`` for ignore, and
    ``1..num_classes`` for matched foreground classes.
    """
    if ignore_thresh > match_thresh:
        raise ValueError(f"ignore_thresh ({ignore_thresh}) must be <= match_thresh ({match_thresh})")

    img_h = tf.cast(input_size[0], tf.float32)
    img_w = tf.cast(input_size[1], tf.float32)
    flattened_priors = tf.concat([tf.reshape(p, [-1, 4]) for p in priors], axis=0)
    prior_boxes = prior_to_box(flattened_priors)
    num_priors = tf.shape(flattened_priors)[0]

    def encode(bboxes: tf.Tensor, classes: tf.Tensor | None = None) -> tf.Tensor:
        boxes = tf.cast(bboxes, tf.float32)
        if classes is None:
            cls = tf.zeros([tf.shape(boxes)[0]], dtype=tf.int32)
        else:
            cls = tf.cast(classes, tf.int32)

        # Mask out -1 padding and degenerate (zero/negative area) boxes before matching.
        valid_mask = (
            (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
            & (boxes[:, 0] >= 0.0)
            & (boxes[:, 1] >= 0.0)
            & (cls >= 0)
        )
        valid_boxes = tf.boolean_mask(boxes, valid_mask)
        valid_cls = tf.boolean_mask(cls, valid_mask)

        def _empty_targets() -> tf.Tensor:
            return tf.zeros([num_priors, 5], dtype=tf.float32)

        def _match_targets() -> tf.Tensor:
            norm_boxes = tf.stack(
                [
                    valid_boxes[:, 0] / img_w,
                    valid_boxes[:, 1] / img_h,
                    valid_boxes[:, 2] / img_w,
                    valid_boxes[:, 3] / img_h,
                ],
                axis=-1,
            )
            norm_boxes = tf.clip_by_value(norm_boxes, 0.0, 1.0)
            overlaps = _iou(norm_boxes, prior_boxes)  # [num_obj, num_priors]

            # Best prior per ground-truth object (guarantees every object has >= 1 positive anchor).
            best_prior_idx = tf.argmax(overlaps, axis=1, output_type=tf.int32)  # [num_obj]

            # Best ground-truth object per prior.
            best_truth_overlap = tf.reduce_max(overlaps, axis=0)  # [num_priors]
            best_truth_idx = tf.argmax(overlaps, axis=0, output_type=tf.int32)  # [num_priors]

            # Force bipartite best prior for each ground-truth object to positive.
            num_obj = tf.shape(best_prior_idx)[0]
            updates_idx = tf.range(num_obj, dtype=tf.int32)
            updates_ov = tf.fill([num_obj], tf.constant(2.0, dtype=tf.float32))
            best_truth_idx = tf.tensor_scatter_nd_update(
                best_truth_idx, best_prior_idx[:, tf.newaxis], updates_idx
            )
            best_truth_overlap = tf.tensor_scatter_nd_update(
                best_truth_overlap, best_prior_idx[:, tf.newaxis], updates_ov
            )

            matched_boxes = tf.gather(norm_boxes, best_truth_idx)
            matched_cls = tf.cast(tf.gather(valid_cls, best_truth_idx) + 1, tf.float32)

            # 0: background, -1: ignore, 1..num_classes: positive foreground class.
            conf_t = tf.where(
                best_truth_overlap >= match_thresh,
                matched_cls,
                tf.zeros_like(best_truth_overlap),
            )
            ignore_mask = (best_truth_overlap < match_thresh) & (best_truth_overlap >= ignore_thresh)
            conf_t = tf.where(ignore_mask, tf.fill(tf.shape(conf_t), -1.0), conf_t)

            loc_t = _encode_bbox(matched_boxes, flattened_priors)
            return tf.concat([conf_t[:, tf.newaxis], loc_t], axis=-1)

        return tf.cond(tf.shape(valid_boxes)[0] > 0, _match_targets, _empty_targets)

    return encode


def decode(preds: list[tf.Tensor] | tf.Tensor, priors: list[tf.Tensor], num_classes: int = 1) -> tuple[tf.Tensor, tf.Tensor]:
    """Decode flattened RetinaNet outputs into normalized boxes and class probabilities.

    Args:
        preds: Either a list of level tensors ``(B, H, W, A, C + 4)`` or a single
            2D tensor ``(num_priors, C + 4)``.
        priors: Pyramid priors returned by ``prior_box``.
        num_classes: Number of foreground classes ``C``.

    Returns:
        ``(boxes, probs)`` shaped ``(B, num_priors, 4)`` and ``(B, num_priors, C)``
        (or unbatched if ``preds`` was 2D).
    """
    flattened_priors = tf.concat([tf.reshape(p, [-1, 4]) for p in priors], axis=0)
    if isinstance(preds, (list, tuple)):
        batch = tf.shape(preds[0])[0]
        flat = tf.concat([tf.reshape(p, [batch, -1, num_classes + 4]) for p in preds], axis=1)
        probs = flat[..., :num_classes]
        boxes = _decode_bbox(flat[..., num_classes:], flattened_priors[tf.newaxis, :, :])
        return tf.clip_by_value(boxes, 0.0, 1.0), probs

    probs = preds[:, :num_classes]
    boxes = _decode_bbox(preds[:, num_classes:], flattened_priors)
    return tf.clip_by_value(boxes, 0.0, 1.0), probs