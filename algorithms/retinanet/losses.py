"""Multi-class alpha-balanced Focal Loss and Smooth-L1 localization loss for RetinaNet."""

from __future__ import annotations

import tensorflow as tf


def _smooth_l1_loss(y_true: tf.Tensor, y_pred: tf.Tensor, beta: float = 0.11) -> tf.Tensor:
    """Smooth-L1 loss summed over the 4 box coordinates (beta=1/9 matches RetinaNet/mmdet)."""
    diff = tf.abs(y_pred - y_true)
    return tf.where(diff < beta, 0.5 * tf.square(diff) / beta, diff - 0.5 * beta)


def _focal_loss(
    y_true_onehot: tf.Tensor,
    y_pred: tf.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> tf.Tensor:
    """Element-wise alpha-balanced binary sigmoid Focal Loss."""
    p = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    p_t = y_true_onehot * p + (1.0 - y_true_onehot) * (1.0 - p)
    alpha_t = y_true_onehot * alpha + (1.0 - y_true_onehot) * (1.0 - alpha)
    return -alpha_t * tf.pow(1.0 - p_t, gamma) * tf.math.log(tf.maximum(p_t, 1e-7))


def get_losses(
    labels: tf.Tensor,
    preds: list[tf.Tensor],
    num_classes: int,
    alpha: float = 0.25,
    gamma: float = 2.0,
    beta: float = 0.11,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Compute RetinaNet (loss_loc, loss_class) normalized by max(num_pos, 1).

    Fixes the 2021 single-class hardcoding, missing alpha=0.25 foreground balance,
    all-anchor denominator dilution, and zero-positive NaN localization loss.
    """
    batch_size = tf.shape(labels)[0]
    flat_preds = tf.concat(
        [tf.reshape(pred, [batch_size, -1, num_classes + 4]) for pred in preds],
        axis=1,
    )

    cls_target_id = tf.cast(tf.round(labels[..., 0]), tf.int32)  # (B, A): -1, 0, 1..C
    loc_true = labels[..., 1:]                                    # (B, A, 4)

    cls_pred = flat_preds[..., :num_classes]                      # (B, A, C)
    loc_pred = flat_preds[..., num_classes:]                      # (B, A, 4)

    mask_pos = cls_target_id > 0
    mask_valid = cls_target_id >= 0
    num_pos = tf.reduce_sum(tf.cast(mask_pos, tf.float32))
    denom = tf.maximum(num_pos, 1.0)

    # Localization loss (Smooth-L1 over positive anchors only; safe 0.0 when num_pos == 0).
    pos_f = tf.cast(mask_pos, tf.float32)[..., tf.newaxis]
    loc_err = _smooth_l1_loss(loc_true, loc_pred, beta=beta) * pos_f
    loss_loc = tf.reduce_sum(loc_err) / denom

    # Multi-class one-hot targets: background (0) -> all zeros, positive (k) -> e_{k-1}.
    fg_idx = tf.maximum(cls_target_id - 1, 0)
    onehot = tf.one_hot(fg_idx, depth=num_classes, dtype=tf.float32) * pos_f

    valid_f = tf.cast(mask_valid, tf.float32)[..., tf.newaxis]
    fl = _focal_loss(onehot, cls_pred, alpha=alpha, gamma=gamma) * valid_f
    loss_class = tf.reduce_sum(fl) / denom

    return loss_loc, loss_class