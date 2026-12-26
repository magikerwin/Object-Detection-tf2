"""CornerNet-Lite loss: penalty-reduced Gaussian Focal, offset Smooth-L1, and AE pull/push."""

from __future__ import annotations

import tensorflow as tf


def gaussian_focal_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> tf.Tensor:
    """Penalty-reduced focal loss from CornerNet (Law & Deng, ECCV 2018)."""
    p = tf.clip_by_value(y_pred, 1e-6, 1.0 - 1e-6)
    pos_mask = tf.cast(tf.equal(y_true, 1.0), tf.float32)
    neg_mask = 1.0 - pos_mask

    pos_loss = -tf.pow(1.0 - p, alpha) * tf.math.log(p) * pos_mask
    neg_weight = tf.pow(1.0 - y_true, beta)
    neg_loss = -neg_weight * tf.pow(p, alpha) * tf.math.log(1.0 - p) * neg_mask

    num_pos = tf.maximum(tf.reduce_sum(pos_mask), 1.0)
    return tf.reduce_sum(pos_loss + neg_loss) / num_pos


def associative_embedding_loss(
    e_tl: tf.Tensor,
    e_br: tf.Tensor,
    obj_mask: tf.Tensor,
    margin: float = 1.0,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Compute 1-D associative embedding (pull_loss, push_loss) per batch.

    Args:
        e_tl: (B, M) top-left embedding values at object corners.
        e_br: (B, M) bottom-right embedding values at object corners.
        obj_mask: (B, M) binary mask (1 for valid objects, 0 for padding).
    """
    mask_f = tf.cast(obj_mask, tf.float32)
    num_obj = tf.maximum(tf.reduce_sum(mask_f), 1.0)

    e_mean = 0.5 * (e_tl + e_br)
    pull_raw = (tf.square(e_tl - e_mean) + tf.square(e_br - e_mean)) * mask_f
    pull_loss = tf.reduce_sum(pull_raw) / num_obj

    # Pairwise push across distinct valid objects within each image.
    diff = tf.abs(e_mean[:, :, tf.newaxis] - e_mean[:, tf.newaxis, :])  # (B, M, M)
    pair_mask = mask_f[:, :, tf.newaxis] * mask_f[:, tf.newaxis, :]
    m = tf.shape(e_mean)[1]
    off_diag = 1.0 - tf.eye(m, dtype=tf.float32)[tf.newaxis, :, :]
    valid_pairs = pair_mask * off_diag

    push_raw = tf.nn.relu(float(margin) - diff) * valid_pairs
    num_pairs = tf.maximum(tf.reduce_sum(valid_pairs), 1.0)
    push_loss = tf.reduce_sum(push_raw) / num_pairs
    return pull_loss, push_loss


def _gather_at_yx(feat: tf.Tensor, idx_yx: tf.Tensor) -> tf.Tensor:
    """Gather (B, M, C) features from (B, H, W, C) tensor at (B, M, 2) [y, x] indices."""
    batch = tf.shape(feat)[0]
    m = tf.shape(idx_yx)[1]
    b_idx = tf.broadcast_to(tf.range(batch)[:, tf.newaxis, tf.newaxis], [batch, m, 1])
    coords = tf.concat([b_idx, tf.cast(idx_yx, tf.int32)], axis=-1)
    return tf.gather_nd(feat, coords)


def _smooth_l1(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    diff = tf.abs(y_pred - y_true)
    return tf.where(diff < 1.0, 0.5 * tf.square(diff), diff - 0.5)


def get_cornernet_losses(
    targets: dict[str, tf.Tensor],
    tl_out: tf.Tensor,
    br_out: tf.Tensor,
    num_classes: int,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """Return (loss_focal, loss_offset, loss_pull, loss_push) for CornerNet-Lite."""
    tl_hm_p = tl_out[..., :num_classes]
    tl_off_p = tl_out[..., num_classes : num_classes + 2]
    tl_emb_p = tl_out[..., num_classes + 2 : num_classes + 3]

    br_hm_p = br_out[..., :num_classes]
    br_off_p = br_out[..., num_classes : num_classes + 2]
    br_emb_p = br_out[..., num_classes + 2 : num_classes + 3]

    loss_focal = gaussian_focal_loss(targets["tl_hm"], tl_hm_p) + gaussian_focal_loss(
        targets["br_hm"], br_hm_p
    )

    obj_mask = tf.cast(targets["obj_mask"], tf.float32)
    denom = tf.maximum(tf.reduce_sum(obj_mask), 1.0)

    tl_off_g = _gather_at_yx(tl_off_p, targets["tl_idx"])
    br_off_g = _gather_at_yx(br_off_p, targets["br_idx"])
    off_err = (
        tf.reduce_sum(_smooth_l1(targets["tl_off"], tl_off_g), axis=-1)
        + tf.reduce_sum(_smooth_l1(targets["br_off"], br_off_g), axis=-1)
    )
    loss_offset = tf.reduce_sum(off_err * obj_mask) / denom

    tl_emb_g = tf.squeeze(_gather_at_yx(tl_emb_p, targets["tl_idx"]), axis=-1)
    br_emb_g = tf.squeeze(_gather_at_yx(br_emb_p, targets["br_idx"]), axis=-1)
    loss_pull, loss_push = associative_embedding_loss(tl_emb_g, br_emb_g, obj_mask)

    return loss_focal, loss_offset, loss_pull, loss_push
