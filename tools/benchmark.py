"""Shared-backbone benchmark runner comparing RetinaNet, FCOS, and CornerNet-Lite."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from dataset.synthetic import SYNTHETIC_DET_CLASSES, generate_detection_split
from train import train_and_evaluate


def _image_to_data_uri(img_float01: np.ndarray) -> str:
    buf = io.BytesIO()
    arr = np.clip(img_float01 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _pick_showcase_scene(gt_boxes_list: list[np.ndarray], gt_classes_list: list[np.ndarray]) -> int:
    """Pick a test scene containing a triangle plus at least one other distinct class."""
    best_idx = 0
    best_score = -1
    for i, (boxes, classes) in enumerate(zip(gt_boxes_list, gt_classes_list)):
        uniq = set(int(c) for c in classes.tolist())
        score = len(uniq) * 10 + (5 if 2 in uniq else 0) + min(boxes.shape[0], 4)
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


def run_benchmark(
    train_samples: int = 640,
    test_samples: int = 160,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 2e-3,
    backbone_weights: str | None = "imagenet",
    seed: int = 42,
    output_json: str | Path | None = None,
) -> dict:
    """Train and evaluate all three detectors on the exact same backbone & split."""
    input_size = (128, 128)
    cfg = {
        "batch_size": batch_size,
        "input_shape": [input_size[0], input_size[1], 3],
        "num_classes": len(SYNTHETIC_DET_CLASSES),
        "max_num_objects": 4,
        "learning_rate": lr,
        "weights_decay": 1e-4,
        "steps": [8, 16, 32],
        "anchor_sizes": [[16, 16], [28, 28], [36, 36], [52, 52], [64, 64], [84, 84]],
        "match_thresh": 0.45,
        "ignore_thresh": 0.30,
    }

    print(
        f"Shared benchmark | train={train_samples} test={test_samples} "
        f"epochs={epochs} backbone={backbone_weights or 'random'} seed={seed}"
    )
    train_data = generate_detection_split(train_samples, image_size=input_size, max_objects=4, seed=seed)
    val_data = generate_detection_split(test_samples, image_size=input_size, max_objects=4, seed=seed + 100)

    x_val, gt_b_val, gt_c_val, _, _ = val_data
    scene_idx = _pick_showcase_scene(gt_b_val, gt_c_val)

    gt_boxes_norm = []
    for box in gt_b_val[scene_idx]:
        gt_boxes_norm.append(
            [
                round(float(box[0] / input_size[1]), 4),
                round(float(box[1] / input_size[0]), 4),
                round(float(box[2] / input_size[1]), 4),
                round(float(box[3] / input_size[0]), 4),
            ]
        )

    results = []
    loss_curves = {}
    scene_preds = {}
    extras_out = {}

    for algo, label in (
        ("retinanet", "RetinaNet (Anchor-Based)"),
        ("fcos", "FCOS (Anchor-Free + Center-ness)"),
        ("cornernet", "CornerNet-Lite (Paired Keypoints)"),
    ):
        res = train_and_evaluate(
            algo=algo,
            cfg=cfg,
            train_data=train_data,
            val_data=val_data,
            epochs=epochs,
            backbone_weights=backbone_weights,
            seed=seed,
            verbose=True,
        )
        m = res["metrics"]
        print(
            f"  -> {label}: mAP@50={m['map_50']:.4f} mAP@75={m['map_75']:.4f} "
            f"mAP@50:95={m['map_50_95']:.4f} infer={res['infer_ms_per_img']:.2f}ms/img"
        )
        results.append(
            {
                "key": algo,
                "name": label,
                "params": res["params"],
                "trainable_params": res["trainable_params"],
                "infer_ms_per_img": res["infer_ms_per_img"],
                **m,
            }
        )
        loss_curves[algo] = res["loss_history"]

        pb = res["pred_boxes"][scene_idx]
        ps = res["pred_scores"][scene_idx]
        pc = res["pred_classes"][scene_idx]
        keep = [i for i in range(len(ps)) if float(ps[i]) >= 0.20][:8]
        scene_preds[algo] = [
            {
                "box": [round(float(v), 4) for v in pb[i]],
                "score": round(float(ps[i]), 4),
                "class_id": int(pc[i]),
            }
            for i in keep
        ]

        if algo == "fcos" and "p3_centerness" in res["extras"]:
            ctr_map = res["extras"]["p3_centerness"][scene_idx]
            extras_out["fcos_p3_centerness"] = [
                [round(float(v), 3) for v in row] for row in ctr_map
            ]
        if algo == "cornernet" and "tl_heatmap" in res["extras"]:
            tl_max = np.max(res["extras"]["tl_heatmap"][scene_idx], axis=-1)
            br_max = np.max(res["extras"]["br_heatmap"][scene_idx], axis=-1)
            extras_out["cornernet_tl_max"] = [
                [round(float(v), 3) for v in row] for row in tl_max
            ]
            extras_out["cornernet_br_max"] = [
                [round(float(v), 3) for v in row] for row in br_max
            ]

    payload = {
        "config": {
            "dataset": "synthetic-3class-multiscale",
            "backbone": "MobileNetV2(alpha=0.35) + FPN(64)",
            "backbone_weights": backbone_weights or "none",
            "input_shape": [input_size[0], input_size[1], 3],
            "classes": SYNTHETIC_DET_CLASSES,
            "train_samples": int(train_samples),
            "test_samples": int(test_samples),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(lr),
            "seed": int(seed),
        },
        "results": results,
        "loss_curves": loss_curves,
        "showcase_scene": {
            "test_index": int(scene_idx),
            "image_data_uri": _image_to_data_uri(x_val[scene_idx]),
            "gt_boxes": gt_boxes_norm,
            "gt_classes": [int(c) for c in gt_c_val[scene_idx].tolist()],
            "predictions": scene_preds,
            **extras_out,
        },
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved benchmark results to {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared-backbone 3-detector benchmark.")
    parser.add_argument("--train-samples", type=int, default=640)
    parser.add_argument("--test-samples", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--backbone-weights", type=str, default="imagenet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    bw = None if args.backbone_weights.lower() == "none" else args.backbone_weights
    run_benchmark(
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        backbone_weights=bw,
        seed=args.seed,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
