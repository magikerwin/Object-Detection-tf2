"""FCOS loss: alpha-Focal classification + centerness-weighted GIoU + centerness BCE."""

from __future__ import annotations

import tensorflow as tf

from algorithms.common.metrics import giou_loss
from algorithms.retinanet.losses import _focal_loss


def get_fcos_losses(
    targets: list[tf.Tensor],
    preds: list[tf.Tensor],
    num_classes: int,
    input_size: tuple[int, int],
    strides: tuple[int, ...] = (8, 16, 32),
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Compute (loss_cls, loss_giou, loss_ctr) aggregated across pyramid levels."""
    img_h = tf.cast(input_size[0], tf.float32)
    img_w = tf.cast(input_size[1], tf.float32)

    cls_sum = tf.constant(0.0, dtype=tf.float32)
    giou_sum = tf.constant(0.0, dtype=tf.float32)
    ctr_sum = tf.constant(0.0, dtype=tf.float32)
    num_pos = tf.constant(0.0, dtype=tf.float32)
    ctr_weight_sum = tf.constant(0.0, dtype=tf.float32)

    for tgt, pred, stride in zip(targets, preds, strides):
        tgt_f = tf.cast(tgt, tf.float32)
        pred_f = tf.cast(pred, tf.float32)
        hl = tf.shape(pred_f)[1]
        wl = tf.shape(pred_f)[2]

        cls_id = tf.cast(tf.round(tgt_f[..., 0]), tf.int32)
        pos_mask = cls_id > 0
        pos_f = tf.cast(pos_mask, tf.float32)

        # Classification focal loss across all cells.
        onehot = tf.one_hot(tf.maximum(cls_id - 1, 0), depth=num_classes, dtype=tf.float32)
        onehot = onehot * pos_f[..., tf.newaxis]
        cls_pred = pred_f[..., :num_classes]
        cls_sum += tf.reduce_sum(_focal_loss(onehot, cls_pred, alpha=alpha, gamma=gamma))

        num_pos += tf.reduce_sum(pos_f)

        # Center-ness BCE over positive cells.
        ctr_true = tgt_f[..., 5]
        ctr_pred = tf.clip_by_value(pred_f[..., num_classes + 4], 1e-7, 1.0 - 1e-7)
        bce = -(ctr_true * tf.math.log(ctr_pred) + (1.0 - ctr_true) * tf.math.log(1.0 - ctr_pred))
        ctr_sum += tf.reduce_sum(bce * pos_f)

        # Decoded GIoU loss weighted by ground-truth center-ness over positive cells.
        ys = ((tf.cast(tf.range(hl), tf.float32) + 0.5) * float(stride)) / img_h
        xs = ((tf.cast(tf.range(wl), tf.float32) + 0.5) * float(stride)) / img_w
        gx, gy = tf.meshgrid(xs, ys)
        gx = gx[tf.newaxis, ...]
        gy = gy[tf.newaxis, ...]

        ltrb_true = tgt_f[..., 1:5]
        ltrb_pred = pred_f[..., num_classes : num_classes + 4]

        gt_xyxy = tf.stack(
            [gx - ltrb_true[..., 0], gy - ltrb_true[..., 1], gx + ltrb_true[..., 2], gy + ltrb_true[..., 3]],
            axis=-1,
        )
        pr_xyxy = tf.stack(
            [gx - ltrb_pred[..., 0], gy - ltrb_pred[..., 1], gx + ltrb_pred[..., 2], gy + ltrb_pred[..., 3]],
            axis=-1,
        )
        g_loss = giou_loss(tf.reshape(gt_xyxy, [-1, 4]), tf.reshape(pr_xyxy, [-1, 4]))
        g_loss = tf.reshape(g_loss, tf.shape(pos_f))

        w = ctr_true * pos_f
        giou_sum += tf.reduce_sum(g_loss * w)
        ctr_weight_sum += tf.reduce_sum(w)

    denom = tf.maximum(num_pos, 1.0)
    loss_cls = cls_sum / denom
    loss_giou = giou_sum / tf.maximum(ctr_weight_sum, 1.0)
    loss_ctr = ctr_sum / denom
    return loss_cls, loss_giou, loss_ctr
