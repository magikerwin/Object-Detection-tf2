"""CornerNet-Lite with differentiable Corner Pooling and 1-D associative embeddings."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from algorithms.common.networks import ConvBlock, FPN, getFeatureExtractor, prior_bias_init


def _cummax_right(x: tf.Tensor) -> tf.Tensor:
    """For each (y, x), compute max over [x .. W-1] via O(log W) doubling."""
    neg_inf = tf.constant(-1e9, dtype=x.dtype)
    static_w = x.shape[2]
    if static_w is not None:
        t = x
        shift = 1
        shp = tf.shape(t)
        while shift < int(static_w):
            pad = tf.fill([shp[0], shp[1], shift, shp[3]], neg_inf)
            t = tf.maximum(t, tf.concat([t[:, :, shift:, :], pad], axis=2))
            shift *= 2
        return t

    w = tf.shape(x)[2]

    def cond(shift, _t):
        return shift < w

    def body(shift, t):
        pad = tf.fill([tf.shape(t)[0], tf.shape(t)[1], shift, tf.shape(t)[3]], neg_inf)
        shifted = tf.concat([t[:, :, shift:, :], pad], axis=2)
        return shift * 2, tf.maximum(t, shifted)

    _, out = tf.while_loop(cond, body, [tf.constant(1), x])
    return out


def _cummax_down(x: tf.Tensor) -> tf.Tensor:
    """For each (y, x), compute max over [y .. H-1] via O(log H) doubling."""
    neg_inf = tf.constant(-1e9, dtype=x.dtype)
    static_h = x.shape[1]
    if static_h is not None:
        t = x
        shift = 1
        shp = tf.shape(t)
        while shift < int(static_h):
            pad = tf.fill([shp[0], shift, shp[2], shp[3]], neg_inf)
            t = tf.maximum(t, tf.concat([t[:, shift:, :, :], pad], axis=1))
            shift *= 2
        return t

    h = tf.shape(x)[1]

    def cond(shift, _t):
        return shift < h

    def body(shift, t):
        pad = tf.fill([tf.shape(t)[0], shift, tf.shape(t)[2], tf.shape(t)[3]], neg_inf)
        shifted = tf.concat([t[:, shift:, :, :], pad], axis=1)
        return shift * 2, tf.maximum(t, shifted)

    _, out = tf.while_loop(cond, body, [tf.constant(1), x])
    return out


def _cummax_left(x: tf.Tensor) -> tf.Tensor:
    """For each (y, x), compute max over [0 .. x] via O(log W) doubling."""
    neg_inf = tf.constant(-1e9, dtype=x.dtype)
    static_w = x.shape[2]
    if static_w is not None:
        t = x
        shift = 1
        shp = tf.shape(t)
        while shift < int(static_w):
            pad = tf.fill([shp[0], shp[1], shift, shp[3]], neg_inf)
            t = tf.maximum(t, tf.concat([pad, t[:, :, :-shift, :]], axis=2))
            shift *= 2
        return t

    w = tf.shape(x)[2]

    def cond(shift, _t):
        return shift < w

    def body(shift, t):
        pad = tf.fill([tf.shape(t)[0], tf.shape(t)[1], shift, tf.shape(t)[3]], neg_inf)
        shifted = tf.concat([pad, t[:, :, :-shift, :]], axis=2)
        return shift * 2, tf.maximum(t, shifted)

    _, out = tf.while_loop(cond, body, [tf.constant(1), x])
    return out


def _cummax_up(x: tf.Tensor) -> tf.Tensor:
    """For each (y, x), compute max over [0 .. y] via O(log H) doubling."""
    neg_inf = tf.constant(-1e9, dtype=x.dtype)
    static_h = x.shape[1]
    if static_h is not None:
        t = x
        shift = 1
        shp = tf.shape(t)
        while shift < int(static_h):
            pad = tf.fill([shp[0], shift, shp[2], shp[3]], neg_inf)
            t = tf.maximum(t, tf.concat([pad, t[:, :-shift, :, :]], axis=1))
            shift *= 2
        return t

    h = tf.shape(x)[1]

    def cond(shift, _t):
        return shift < h

    def body(shift, t):
        pad = tf.fill([tf.shape(t)[0], shift, tf.shape(t)[2], tf.shape(t)[3]], neg_inf)
        shifted = tf.concat([pad, t[:, :-shift, :, :]], axis=1)
        return shift * 2, tf.maximum(t, shifted)

    _, out = tf.while_loop(cond, body, [tf.constant(1), x])
    return out


@keras.utils.register_keras_serializable(package="object_detection")
class TopLeftCornerPool(layers.Layer):
    """Sums right-ward max (top edge) and down-ward max (left edge) at each pixel."""

    def call(self, inputs):
        if isinstance(inputs, (list, tuple)):
            top_feat, left_feat = inputs
        else:
            top_feat, left_feat = inputs, inputs
        return _cummax_right(top_feat) + _cummax_down(left_feat)


@keras.utils.register_keras_serializable(package="object_detection")
class BottomRightCornerPool(layers.Layer):
    """Sums left-ward max (bottom edge) and up-ward max (right edge) at each pixel."""

    def call(self, inputs):
        if isinstance(inputs, (list, tuple)):
            bot_feat, right_feat = inputs
        else:
            bot_feat, right_feat = inputs, inputs
        return _cummax_left(bot_feat) + _cummax_up(right_feat)


def _corner_branch(
    x,
    pool_layer,
    num_classes: int,
    wd: float,
    prefix: str,
    branch_channels: int = 48,
    fused_channels: int = 64,
):
    """Predict corner heatmap (C), sub-pixel offset (2), and 1-D associative embedding (1)."""
    b1 = ConvBlock(x, f=branch_channels, k=3, s=1, wd=wd)
    b2 = ConvBlock(x, f=branch_channels, k=3, s=1, wd=wd)
    pooled = pool_layer([b1, b2])
    skip = ConvBlock(x, f=branch_channels, k=1, s=1, wd=wd)
    fused = ConvBlock(layers.Add()([pooled, skip]), f=fused_channels, k=3, s=1, wd=wd)

    hm = layers.Conv2D(
        filters=num_classes,
        kernel_size=1,
        strides=1,
        activation="sigmoid",
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
        bias_initializer=prior_bias_init(0.01),
        name=f"{prefix}_heatmap",
    )(fused)
    off = layers.Conv2D(
        filters=2,
        kernel_size=1,
        strides=1,
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
        name=f"{prefix}_offset",
    )(fused)
    emb = layers.Conv2D(
        filters=1,
        kernel_size=1,
        strides=1,
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
        name=f"{prefix}_embed",
    )(fused)
    return layers.Concatenate(axis=-1, name=f"{prefix}_out")([hm, off, emb])


def getCornerNetModel(
    input_shape: tuple[int, int, int],
    num_classes: int,
    weights_decay: float = 1e-4,
    backbone_weights: str | None = "imagenet",
    trainable_backbone: bool = False,
    backbone_alpha: float = 0.35,
    fpn_channels: int = 64,
    name: str = "CornerNetLiteModel",
) -> keras.Model:
    """Build CornerNet-Lite on the shared MobileNetV2 + FPN backbone upsampled to stride 4."""
    extractor = getFeatureExtractor(
        input_shape=input_shape,
        backbone_weights=backbone_weights,
        trainable_backbone=trainable_backbone,
        backbone_alpha=backbone_alpha,
    )

    fused_ch = int(fpn_channels)
    branch_ch = max(48, fused_ch // 2)
    feat_inputs = [
        keras.Input(shape=tuple(int(d) for d in t.shape[1:]), name=f"cn_c{i + 3}")
        for i, t in enumerate(extractor.outputs)
    ]
    p3, _p4, _p5 = FPN(inputs=feat_inputs, wd=weights_decay, out_channels=fused_ch)

    # Upsample FPN P3 (stride 8) -> stride 4 corner map.
    up_p3 = layers.UpSampling2D(size=(2, 2), interpolation="bilinear", name="cn_up_s4")(p3)
    feat_s4 = ConvBlock(up_p3, f=fused_ch, k=3, s=1, wd=weights_decay)

    tl_out = _corner_branch(
        feat_s4,
        TopLeftCornerPool(name="tl_corner_pool"),
        num_classes,
        weights_decay,
        prefix="tl",
        branch_channels=branch_ch,
        fused_channels=fused_ch,
    )
    br_out = _corner_branch(
        feat_s4,
        BottomRightCornerPool(name="br_corner_pool"),
        num_classes,
        weights_decay,
        prefix="br",
        branch_channels=branch_ch,
        fused_channels=fused_ch,
    )
    head_model = keras.Model(inputs=feat_inputs, outputs=[tl_out, br_out], name=f"{name}_head")

    inputs = keras.Input(shape=input_shape, name="input_tensor")
    full_model = keras.Model(inputs=inputs, outputs=head_model(extractor(inputs)), name=name)
    full_model.extractor = extractor
    full_model.head_model = head_model
    return full_model
