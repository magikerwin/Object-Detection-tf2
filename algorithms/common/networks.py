"""Shared MobileNetV2 backbone, Keras 3 FPN neck, and focal-init detection heads."""

from __future__ import annotations

import math

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def _regularizer(weights_decay: float):
    """L2 kernel regularizer (returns None when weights_decay <= 0)."""
    if weights_decay and weights_decay > 0.0:
        return keras.regularizers.l2(weights_decay)
    return None


def _kernel_init():
    """He normal initializer."""
    return keras.initializers.HeNormal()


def prior_bias_init(prior_prob: float = 0.01):
    """Focal-loss foreground prior bias initializer: -log((1 - pi) / pi)."""
    bias = -math.log((1.0 - prior_prob) / prior_prob)
    return keras.initializers.Constant(bias)


@keras.utils.register_keras_serializable(package="object_detection")
class ResizeToMatch(layers.Layer):
    """Nearest-neighbor resize matching a target feature map's spatial (H, W)."""

    def call(self, inputs):
        source, target = inputs
        target_hw = tf.shape(target)[1:3]
        return tf.image.resize(source, target_hw, method="nearest")


def ConvBlock(x, f: int, k: int = 3, s: int = 1, wd: float = 1e-4):
    """Conv2D + BatchNorm + ReLU block compatible with Keras 3 Functional graphs."""
    out = layers.Conv2D(
        filters=f,
        kernel_size=k,
        strides=s,
        use_bias=False,
        padding="same",
        kernel_initializer=_kernel_init(),
        kernel_regularizer=_regularizer(wd),
    )(x)
    out = layers.BatchNormalization()(out)
    return layers.ReLU()(out)


def getFeatureExtractor(
    input_shape: tuple[int, int, int],
    backbone_weights: str | None = "imagenet",
    trainable_backbone: bool = False,
    backbone_alpha: float = 0.35,
    name: str = "extractor",
) -> keras.Model:
    """Build MobileNetV2 multi-scale extractor outputting (P3, P4, P5).

    Expects float32 inputs in [0, 1] and rescales them internally to [-1, 1].
    Extracts pyramid stages by canonical layer names (strides 8, 16, 32) instead
    of fragile numeric indices, and freezes BatchNormalization statistics when
    using ImageNet weights so small-batch updates cannot corrupt running stats.
    """
    inp = keras.Input(shape=input_shape, name="backbone_input")
    scaled = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_norm")(inp)

    base = keras.applications.MobileNetV2(
        input_tensor=scaled,
        alpha=float(backbone_alpha),
        include_top=False,
        weights=backbone_weights,
    )

    if backbone_weights == "imagenet":
        base.trainable = bool(trainable_backbone)
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
    else:
        base.trainable = bool(trainable_backbone)

    outputs = [
        base.get_layer("block_6_expand_relu").output,   # stride 8  (P3)
        base.get_layer("block_13_expand_relu").output,  # stride 16 (P4)
        base.get_layer("out_relu").output,              # stride 32 (P5)
    ]
    return keras.Model(inputs=inp, outputs=outputs, name=name)


def FPN(inputs, wd: float = 1e-4, out_channels: int = 64):
    """Top-down Feature Pyramid Network returning (P3, P4, P5) with uniform channels."""
    p3 = ConvBlock(x=inputs[0], f=out_channels, k=1, s=1, wd=wd)
    p4 = ConvBlock(x=inputs[1], f=out_channels, k=1, s=1, wd=wd)
    p5 = ConvBlock(x=inputs[2], f=out_channels, k=1, s=1, wd=wd)

    up5 = ResizeToMatch()([p5, p4])
    p4 = ConvBlock(x=layers.Add()([p4, up5]), f=out_channels, k=3, s=1, wd=wd)

    up4 = ResizeToMatch()([p4, p3])
    p3 = ConvBlock(x=layers.Add()([p3, up4]), f=out_channels, k=3, s=1, wd=wd)

    return p3, p4, p5


def BBoxHead(x, num_anchors: int, wd: float = 1e-4, head_channels: int = 32):
    """Anchor-based box delta regression head."""
    out = ConvBlock(x=x, f=head_channels, k=3, s=1, wd=wd)
    out = ConvBlock(x=out, f=head_channels, k=3, s=1, wd=wd)
    return layers.Conv2D(
        filters=num_anchors * 4,
        kernel_size=1,
        strides=1,
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
    )(out)


def ClassHead(
    x,
    num_anchors: int,
    num_classes: int,
    wd: float = 1e-4,
    prior_prob: float = 0.01,
    head_channels: int = 32,
):
    """Anchor-based focal-loss classification head initialized at foreground prior pi."""
    out = ConvBlock(x=x, f=head_channels, k=3, s=1, wd=wd)
    out = ConvBlock(x=out, f=head_channels, k=3, s=1, wd=wd)
    return layers.Conv2D(
        filters=num_anchors * num_classes,
        kernel_size=1,
        strides=1,
        activation="sigmoid",
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
        bias_initializer=prior_bias_init(prior_prob),
    )(out)


def OutputHead(x, num_anchors: int, num_classes: int, wd: float = 1e-4, head_channels: int = 32):
    """Combined per-level classification and box head shaped (B, H, W, A, C + 4)."""
    _, h, w, _ = x.shape
    class_pred = ClassHead(x, num_anchors, num_classes, wd, head_channels=head_channels)
    bbox_pred = BBoxHead(x, num_anchors, wd, head_channels=head_channels)

    class_pred = layers.Reshape((int(h), int(w), num_anchors, num_classes))(class_pred)
    bbox_pred = layers.Reshape((int(h), int(w), num_anchors, 4))(bbox_pred)
    return layers.Concatenate(axis=-1)([class_pred, bbox_pred])