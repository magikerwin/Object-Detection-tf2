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
    backbone_alpha: float = 0.35,
    fpn_channels: int = 64,
    name: str = "RetinaNetModel",
) -> keras.Model:
    """Build RetinaNet sharing the MobileNetV2 + FPN backbone with FCOS and CornerNet."""
    extractor = getFeatureExtractor(
        input_shape=input_shape,
        backbone_weights=backbone_weights,
        trainable_backbone=trainable_backbone,
        backbone_alpha=backbone_alpha,
    )

    head_ch = max(32, int(fpn_channels) // 2)
    feat_inputs = [
        keras.Input(shape=tuple(int(d) for d in t.shape[1:]), name=f"retinanet_c{i + 3}")
        for i, t in enumerate(extractor.outputs)
    ]
    pyramid = FPN(inputs=feat_inputs, wd=weights_decay, out_channels=int(fpn_channels))
    outputs = [
        OutputHead(
            level,
            num_anchors=num_anchors,
            num_classes=num_classes,
            wd=weights_decay,
            head_channels=head_ch,
        )
        for level in pyramid
    ]
    head_model = keras.Model(inputs=feat_inputs, outputs=outputs, name=f"{name}_head")

    inputs = keras.Input(shape=input_shape, name="input_tensor")
    full_model = keras.Model(inputs=inputs, outputs=head_model(extractor(inputs)), name=name)
    full_model.extractor = extractor
    full_model.head_model = head_model
    return full_model