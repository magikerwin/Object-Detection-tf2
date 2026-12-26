"""Shared-backbone benchmark runner comparing RetinaNet, FCOS, and CornerNet-Lite."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import pickle

import numpy as np
from PIL import Image

from algorithms.common.metrics import bbox_iou_np
from algorithms.common.networks import getFeatureExtractor
from dataset.synthetic import SYNTHETIC_DET_CLASSES, generate_detection_split
from dataset.voc2007 import (
    VOC_SUBSET_CLASSES,
    append_horizontal_flips,
    default_voc_cache_dir,
    load_voc2007_split,
)
from train import _extract_features_batched, train_and_evaluate


def _image_to_data_uri(img_float01: np.ndarray) -> str:
    buf = io.BytesIO()
    arr = np.clip(img_float01 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _pick_showcase_scene(
    gt_boxes_norm_list: list[np.ndarray],
    gt_classes_list: list[np.ndarray],
    all_preds: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]],
    dataset: str,
) -> int:
    """Pick a clear multi-class validation scene highlighting detector differences."""
    best_idx = 0
    best_score = -1e9
    for i, (gt_b, gt_c) in enumerate(zip(gt_boxes_norm_list, gt_classes_list)):
        n_gt = int(gt_b.shape[0])
        if n_gt == 0:
            continue
        uniq = set(int(c) for c in gt_c.tolist())
        areas = np.maximum(0.0, gt_b[:, 2] - gt_b[:, 0]) * np.maximum(0.0, gt_b[:, 3] - gt_b[:, 1])
        min_area = float(np.min(areas))

        if dataset == "voc2007":
            score = 0.0
            if 2 <= n_gt <= 4:
                score += 30.0
            elif n_gt == 5:
                score += 10.0
            else:
                score -= 15.0
            if len(uniq) >= 2:
                score += 25.0 + 5.0 * len(uniq)
            if min_area >= 0.035:
                score += 20.0
            elif min_area >= 0.02:
                score += 5.0
            else:
                score -= 15.0
            if 2 in uniq:  # dog (non-rectangular silhouette with background corners)
                score += 8.0
            if 0 in uniq:  # person
                score += 5.0

            # Favor scenes where detectors produce readable, non-trivial predictions.
            tp_total = 0.0
            for algo, (pb_list, ps_list, pc_list) in all_preds.items():
                pb, ps, pc = pb_list[i], ps_list[i], pc_list[i]
                keep = [k for k in range(len(ps)) if float(ps[k]) >= 0.25]
                if not keep:
                    continue
                iou_mat = bbox_iou_np(gt_b, pb[keep])
                matched_gt = set()
                for row_k, k in enumerate(keep):
                    for gi in range(n_gt):
                        if gi in matched_gt or int(pc[k]) != int(gt_c[gi]):
                            continue
                        if iou_mat[gi, row_k] >= 0.45:
                            matched_gt.add(gi)
                            tp_total += 1.0
                            break
            score += tp_total * 6.0
        else:
            score = len(uniq) * 10.0 + (5.0 if 2 in uniq else 0.0) + min(n_gt, 4)

        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


def _default_cfg_for_dataset(
    dataset: str,
    batch_size: int | None,
    lr: float | None,
) -> tuple[dict, list[str], tuple[int, int], int, int, int]:
    if dataset == "voc2007":
        classes = list(VOC_SUBSET_CLASSES)
        input_size = (160, 160)
        cfg = {
            "dataset": "voc2007",
            "batch_size": int(batch_size or 32),
            "input_shape": [input_size[0], input_size[1], 3],
            "num_classes": len(classes),
            "backbone_alpha": 1.0,
            "fpn_channels": 64,
            "max_num_objects": 16,
            "augment_hflip": True,
            "learning_rate": float(lr if lr is not None else 2e-3),
            "lr_schedule": "cosine",
            "weights_decay": 1e-4,
            "steps": [8, 16, 32],
            "anchor_sizes": [
                [20, 20], [14, 28], [28, 14],
                [32, 32], [23, 45], [45, 23],
                [48, 48], [34, 68], [68, 34],
                [72, 72], [51, 102], [102, 51],
                [96, 96], [68, 136], [136, 68],
                [128, 128], [96, 152], [152, 96],
            ],
            "match_thresh": 0.45,
            "ignore_thresh": 0.30,
            "fcos_scale_ranges": [[0.0, 0.16], [0.16, 0.34], [0.34, 2.0]],
        }
        return cfg, classes, input_size, 800, 240, 18

    classes = list(SYNTHETIC_DET_CLASSES)
    input_size = (128, 128)
    cfg = {
        "dataset": "synthetic",
        "batch_size": int(batch_size or 16),
        "input_shape": [input_size[0], input_size[1], 3],
        "num_classes": len(classes),
        "backbone_alpha": 0.35,
        "fpn_channels": 64,
        "max_num_objects": 4,
        "augment_hflip": False,
        "learning_rate": float(lr if lr is not None else 2e-3),
        "lr_schedule": "constant",
        "weights_decay": 1e-4,
        "steps": [8, 16, 32],
        "anchor_sizes": [[16, 16], [28, 28], [36, 36], [52, 52], [64, 64], [84, 84]],
        "match_thresh": 0.45,
        "ignore_thresh": 0.30,
    }
    return cfg, classes, input_size, 640, 160, 20


def run_benchmark(
    dataset: str = "voc2007",
    train_samples: int | None = None,
    test_samples: int | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    backbone_weights: str | None = "imagenet",
    seed: int = 42,
    output_json: str | Path | None = None,
    refresh_cache: bool = False,
) -> dict:
    """Train and evaluate all three detectors on the exact same backbone & split."""
    cfg, classes, input_size, def_tr, def_va, def_ep = _default_cfg_for_dataset(
        dataset, batch_size=batch_size, lr=lr
    )
    n_tr = int(train_samples if train_samples is not None else def_tr)
    n_va = int(test_samples if test_samples is not None else def_va)
    n_ep = int(epochs if epochs is not None else def_ep)
    alpha = float(cfg["backbone_alpha"])
    fpn_ch = int(cfg["fpn_channels"])
    max_obj = int(cfg["max_num_objects"])

    cache_dir: Path | None = None
    cache_key = f"{n_tr}_{n_va}_{n_ep}_{cfg['batch_size']}_{cfg['learning_rate']}_{alpha}_{fpn_ch}_{seed}"
    if dataset == "voc2007" and backbone_weights == "imagenet":
        cache_dir = default_voc_cache_dir() / "bench_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Shared benchmark | dataset={dataset} classes={classes} train={n_tr} val={n_va} "
        f"epochs={n_ep} batch={cfg['batch_size']} lr={cfg['learning_rate']} "
        f"backbone=MobileNetV2(alpha={alpha})+FPN({fpn_ch}) "
        f"weights={backbone_weights or 'none'} seed={seed}",
        flush=True,
    )

    val_ids: list[str] | None = None
    if dataset == "voc2007":
        train_data = load_voc2007_split(
            split="train",
            max_samples=n_tr,
            image_size=input_size,
            classes=classes,
            max_objects=max_obj,
            seed=seed,
        )
        *val_data_tuple, val_ids = load_voc2007_split(
            split="val",
            max_samples=n_va,
            image_size=input_size,
            classes=classes,
            max_objects=max_obj,
            seed=seed + 100,
            return_ids=True,
        )
        val_data = tuple(val_data_tuple)
    else:
        train_data = generate_detection_split(n_tr, image_size=input_size, max_objects=max_obj, seed=seed)
        val_data = generate_detection_split(n_va, image_size=input_size, max_objects=max_obj, seed=seed + 100)

    did_hflip = bool(cfg.get("augment_hflip", False))
    if did_hflip:
        train_data = append_horizontal_flips(train_data, input_size)
        cfg["augment_hflip"] = False
        print(f"  Augmented train split with horizontal flips -> {len(train_data[0])} images", flush=True)

    shared_feats = None
    if backbone_weights == "imagenet":
        feat_cache = cache_dir / f"feats_{cache_key}.npz" if cache_dir is not None else None
        if feat_cache is not None and feat_cache.is_file() and not refresh_cache:
            print(f"  Loading cached shared MobileNetV2 features from {feat_cache.name} ...", flush=True)
            with np.load(feat_cache) as npz:
                shared_feats = [npz["c3"], npz["c4"], npz["c5"]]
        else:
            print("  Pre-extracting shared frozen MobileNetV2 pyramid features once ...", flush=True)
            extractor = getFeatureExtractor(
                input_shape=tuple(cfg["input_shape"]),
                backbone_weights="imagenet",
                trainable_backbone=False,
                backbone_alpha=alpha,
            )
            shared_feats = _extract_features_batched(extractor, train_data[0], batch_size=32)
            if feat_cache is not None:
                np.savez(feat_cache, c3=shared_feats[0], c4=shared_feats[1], c5=shared_feats[2])

    x_val, gt_b_val, gt_c_val, _, _ = val_data
    gt_boxes_norm_list: list[np.ndarray] = []
    for boxes in gt_b_val:
        arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        if arr.shape[0] > 0:
            arr[:, [0, 2]] /= float(input_size[1])
            arr[:, [1, 3]] /= float(input_size[0])
        gt_boxes_norm_list.append(arr)

    results = []
    loss_curves = {}
    all_raw_outputs = {}
    all_preds_tuple = {}

    for algo, label in (
        ("retinanet", "RetinaNet (Anchor-Based)"),
        ("fcos", "FCOS (Anchor-Free + Center-ness)"),
        ("cornernet", "CornerNet-Lite (Paired Keypoints)"),
    ):
        res_cache = cache_dir / f"res_{cache_key}_{algo}.pkl" if cache_dir is not None else None
        ckpt_file = (
            cache_dir / f"ckpt_{cache_key}_{algo}.pkl"
            if (cache_dir is not None and not refresh_cache)
            else None
        )
        if res_cache is not None and res_cache.is_file() and not refresh_cache:
            print(f"  Loading cached result for {algo} from {res_cache.name}", flush=True)
            with res_cache.open("rb") as f:
                res = pickle.load(f)
        else:
            res = train_and_evaluate(
                algo=algo,
                cfg=cfg,
                train_data=train_data,
                val_data=val_data,
                epochs=n_ep,
                backbone_weights=backbone_weights,
                seed=seed,
                precomputed_train_feats=shared_feats,
                epoch_ckpt_path=ckpt_file,
                verbose=True,
            )
            if res_cache is not None:
                with res_cache.open("wb") as f:
                    pickle.dump(res, f)
        m = res["metrics"]
        ap_str = " ".join(f"{classes[int(k)]}={v:.4f}" for k, v in m["per_class_ap50"].items())
        print(
            f"  -> {label}: mAP@50={m['map_50']:.4f} mAP@75={m['map_75']:.4f} "
            f"mAP@50:95={m['map_50_95']:.4f} recall@50={m['mean_recall_50']:.4f} "
            f"infer={res['infer_ms_per_img']:.2f}ms/img | {ap_str}",
            flush=True,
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
        all_raw_outputs[algo] = res
        all_preds_tuple[algo] = (res["pred_boxes"], res["pred_scores"], res["pred_classes"])

    scene_idx = _pick_showcase_scene(gt_boxes_norm_list, gt_c_val, all_preds_tuple, dataset)
    gt_boxes_norm = [
        [round(float(v), 4) for v in row] for row in gt_boxes_norm_list[scene_idx].tolist()
    ]

    scene_preds = {}
    extras_out = {}
    for algo in ("retinanet", "fcos", "cornernet"):
        res = all_raw_outputs[algo]
        pb = res["pred_boxes"][scene_idx]
        ps = res["pred_scores"][scene_idx]
        pc = res["pred_classes"][scene_idx]
        keep = [i for i in range(len(ps)) if float(ps[i]) >= 0.20][:10]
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

    showcase = {
        "test_index": int(scene_idx),
        "image_data_uri": _image_to_data_uri(x_val[scene_idx]),
        "gt_boxes": gt_boxes_norm,
        "gt_classes": [int(c) for c in gt_c_val[scene_idx].tolist()],
        "predictions": scene_preds,
        **extras_out,
    }
    if val_ids is not None:
        showcase["image_id"] = val_ids[scene_idx]

    dataset_label = (
        "pascal-voc-2007-person-car-dog" if dataset == "voc2007" else "synthetic-3class-multiscale"
    )
    payload = {
        "config": {
            "dataset": dataset_label,
            "backbone": f"MobileNetV2(alpha={alpha}) + FPN({fpn_ch})",
            "backbone_weights": backbone_weights or "none",
            "input_shape": [input_size[0], input_size[1], 3],
            "classes": classes,
            "train_samples": int(n_tr),
            "train_effective_samples": int(len(train_data[0])),
            "augment_hflip": did_hflip,
            "test_samples": int(n_va),
            "epochs": int(n_ep),
            "batch_size": int(cfg["batch_size"]),
            "learning_rate": float(cfg["learning_rate"]),
            "lr_schedule": cfg["lr_schedule"],
            "seed": int(seed),
        },
        "results": results,
        "loss_curves": loss_curves,
        "showcase_scene": showcase,
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved benchmark results to {out_path}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared-backbone 3-detector benchmark.")
    parser.add_argument("--dataset", choices=["voc2007", "synthetic"], default="voc2007")
    parser.add_argument("--train-samples", type=int, default=None)
    parser.add_argument("--test-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone-weights", type=str, default="imagenet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()

    bw = None if args.backbone_weights.lower() == "none" else args.backbone_weights
    run_benchmark(
        dataset=args.dataset,
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        backbone_weights=bw,
        seed=args.seed,
        output_json=args.output_json,
        refresh_cache=bool(args.refresh_cache),
    )


if __name__ == "__main__":
    main()
