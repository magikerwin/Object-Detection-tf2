"""RetinaNet single-stage anchor-based detector on shared MobileNetV2 + FPN."""

from __future__ import annotations

from tensorflow import keras

from algorithms.common.networks import FPN, OutputHead, getFeatureExtractor


def getRetinaNetModel(
    input_shape: tuple[int, int, int],
    num_anchors: int,
    num_classes: int,
    weights_decay: float = 1e-4,
    backbone_weights: str | None = "imagenet",
    trainable_backbone: bool = False,
    name: str = "RetinaNetModel",
) -> keras.Model:
    """Build RetinaNet sharing the MobileNetV2 + FPN backbone with FCOS and CornerNet."""
    extractor = getFeatureExtractor(
        input_shape=input_shape,
        backbone_weights=backbone_weights,
        trainable_backbone=trainable_backbone,
    )

    inputs = keras.Input(shape=input_shape, name="input_tensor")
    features = extractor(inputs)
    pyramid = FPN(inputs=features, wd=weights_decay)
    outputs = [
        OutputHead(level, num_anchors=num_anchors, num_classes=num_classes, wd=weights_decay)
        for level in pyramid
    ]
    return keras.Model(inputs=inputs, outputs=outputs, name=name)