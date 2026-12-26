"""Short offline synthetic convergence test across all three detector paradigms."""

from __future__ import annotations

import numpy as np

from dataset.synthetic import generate_detection_split
from train import train_and_evaluate


def test_all_three_detectors_reduce_loss_without_nans():
    cfg = {
        "batch_size": 16,
        "input_shape": [128, 128, 3],
        "num_classes": 3,
        "max_num_objects": 4,
        "learning_rate": 3e-3,
        "weights_decay": 1e-4,
        "steps": [8, 16, 32],
        "anchor_sizes": [[16, 16], [28, 28], [36, 36], [52, 52], [64, 64], [84, 84]],
        "match_thresh": 0.45,
        "ignore_thresh": 0.30,
    }
    train_data = generate_detection_split(32, image_size=(128, 128), max_objects=4, seed=1)
    val_data = generate_detection_split(16, image_size=(128, 128), max_objects=4, seed=2)

    for algo in ("retinanet", "fcos", "cornernet"):
        res = train_and_evaluate(
            algo=algo,
            cfg=cfg,
            train_data=train_data,
            val_data=val_data,
            epochs=4,
            backbone_weights=None,
            seed=1,
            verbose=False,
        )
        losses = res["loss_history"]
        assert len(losses) == 4
        assert np.all(np.isfinite(losses))
        assert losses[-1] < losses[0], f"{algo} loss did not decrease: {losses}"
