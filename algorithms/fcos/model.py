"""Anchor-free FCOS detector sharing MobileNetV2 + FPN with RetinaNet and CornerNet."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from algorithms.common.networks import ConvBlock, FPN, getFeatureExtractor, prior_bias_init


@keras.utils.register_keras_serializable(package="object_detection")
class LearnableScale(layers.Layer):
    """Per-level scalar multiplier before softplus box-offset activation (FCOS)."""

    def __init__(self, init_value: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.init_value = float(init_value)
        self.scale: tf.Variable | None = None

    def build(self, input_shape):
        self.scale = self.add_weight(
            name="scale",
            shape=(1,),
            initializer=keras.initializers.Constant(self.init_value),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs * self.scale

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"init_value": self.init_value})
        return cfg


def _fcos_head(x, num_classes: int, wd: float, level_idx: int, head_channels: int = 32):
    """Per-level FCOS head outputting (B, H, W, C + 4 + 1): [cls, l, t, r, b, centerness]."""
    cls_tower = ConvBlock(x, f=head_channels, k=3, s=1, wd=wd)
    cls_tower = ConvBlock(cls_tower, f=head_channels, k=3, s=1, wd=wd)
    cls_pred = layers.Conv2D(
        filters=num_classes,
        kernel_size=1,
        strides=1,
        activation="sigmoid",
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
        bias_initializer=prior_bias_init(0.01),
        name=f"fcos_cls_p{level_idx + 3}",
    )(cls_tower)

    reg_tower = ConvBlock(x, f=head_channels, k=3, s=1, wd=wd)
    reg_tower = ConvBlock(reg_tower, f=head_channels, k=3, s=1, wd=wd)
    ltrb_raw = layers.Conv2D(
        filters=4,
        kernel_size=1,
        strides=1,
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
        bias_initializer=keras.initializers.Constant(-1.6),
        name=f"fcos_reg_raw_p{level_idx + 3}",
    )(reg_tower)
    ltrb_scaled = LearnableScale(init_value=1.0, name=f"fcos_scale_p{level_idx + 3}")(ltrb_raw)
    ltrb_pred = layers.Activation("softplus", name=f"fcos_ltrb_p{level_idx + 3}")(ltrb_scaled)

    # Center-ness predicts sqrt(min(l,r)/max(l,r) * min(t,b)/max(t,b)) off the reg tower.
    ctr_pred = layers.Conv2D(
        filters=1,
        kernel_size=1,
        strides=1,
        activation="sigmoid",
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
        name=f"fcos_ctr_p{level_idx + 3}",
    )(reg_tower)

    return layers.Concatenate(axis=-1, name=f"fcos_out_p{level_idx + 3}")(
        [cls_pred, ltrb_pred, ctr_pred]
    )


def getFCOSModel(
    input_shape: tuple[int, int, int],
    num_classes: int,
    weights_decay: float = 1e-4,
    backbone_weights: str | None = "imagenet",
    trainable_backbone: bool = False,
    backbone_alpha: float = 0.35,
    fpn_channels: int = 64,
    name: str = "FCOSModel",
) -> keras.Model:
    """Build anchor-free FCOS detector on the shared MobileNetV2 + FPN backbone."""
    extractor = getFeatureExtractor(
        input_shape=input_shape,
        backbone_weights=backbone_weights,
        trainable_backbone=trainable_backbone,
        backbone_alpha=backbone_alpha,
    )

    head_ch = max(32, int(fpn_channels) // 2)
    feat_inputs = [
        keras.Input(shape=tuple(int(d) for d in t.shape[1:]), name=f"fcos_c{i + 3}")
        for i, t in enumerate(extractor.outputs)
    ]
    pyramid = FPN(inputs=feat_inputs, wd=weights_decay, out_channels=int(fpn_channels))
    outputs = [
        _fcos_head(level, num_classes=num_classes, wd=weights_decay, level_idx=idx, head_channels=head_ch)
        for idx, level in enumerate(pyramid)
    ]
    head_model = keras.Model(inputs=feat_inputs, outputs=outputs, name=f"{name}_head")

    inputs = keras.Input(shape=input_shape, name="input_tensor")
    full_model = keras.Model(inputs=inputs, outputs=head_model(extractor(inputs)), name=name)
    full_model.extractor = extractor
    full_model.head_model = head_model
    return full_model
