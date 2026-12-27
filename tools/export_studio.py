"""Export curated real Pascal VOC 2007 val scenes and heatmaps for the static Studio web app."""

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
from dataset.voc2007 import default_voc_cache_dir, load_voc2007_split


def _image_to_jpeg_uri(img_float01: np.ndarray, quality: int = 86) -> str:
    buf = io.BytesIO()
    arr = np.clip(img_float01 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _best_tp_count(
    gt_b: np.ndarray,
    gt_c: np.ndarray,
    pb: np.ndarray,
    ps: np.ndarray,
    pc: np.ndarray,
    score_thresh: float,
    iou_thresh: float,
) -> tuple[int, float]:
    keep = [k for k in range(len(ps)) if float(ps[k]) >= score_thresh]
    if not keep or gt_b.shape[0] == 0:
        return 0, 0.0
    keep.sort(key=lambda k: float(ps[k]), reverse=True)
    iou_mat = bbox_iou_np(gt_b, pb[keep])
    matched = set()
    best_ious = []
    for row_k, k in enumerate(keep):
        best_g, best_v = -1, -1.0
        for gi in range(gt_b.shape[0]):
            if gi in matched or int(pc[k]) != int(gt_c[gi]):
                continue
            v = float(iou_mat[gi, row_k])
            if v >= iou_thresh and v > best_v:
                best_v = v
                best_g = gi
        if best_g >= 0:
            matched.add(best_g)
            best_ious.append(best_v)
    return len(matched), (float(np.mean(best_ious)) if best_ious else 0.0)


def _curate_scenes(
    gt_b_norm: list[np.ndarray],
    gt_c_list: list[np.ndarray],
    val_ids: list[str],
    res_map: dict[str, dict],
    flagship_idx: int,
) -> list[dict]:
    """Select 6 diverse real VOC 2007 val scenes showcasing every detector tradeoff."""
    chosen: list[dict] = [
        {
            "idx": int(flagship_idx),
            "label": f"Kitchen #{val_ids[flagship_idx]}",
            "tag": "Flagship",
            "note": "Cluttered multi-person + dog scene: RetinaNet leads mAP@50, while CornerNet-Lite shows duplicate shared-corner boxes.",
        }
    ]
    used = {int(flagship_idx)}

    def _pick(predicate, scorer, label_fn, tag: str, note: str) -> None:
        best_i = None
        best_s = -1e9
        for i in range(len(gt_b_norm)):
            if i in used:
                continue
            gb, gc = gt_b_norm[i], gt_c_list[i]
            if not predicate(i, gb, gc):
                continue
            s = scorer(i, gb, gc)
            if s > best_s:
                best_s = s
                best_i = i
        if best_i is not None:
            used.add(best_i)
            chosen.append(
                {
                    "idx": int(best_i),
                    "label": label_fn(val_ids[best_i]),
                    "tag": tag,
                    "note": note,
                }
            )

    # 1. IoU 0.75 Reversal: CornerNet matches >=1 TP at IoU 0.75 where RetinaNet misses at 0.75.
    def _cn_reversal_score(i, gb, gc):
        r_tp75, r_iou = _best_tp_count(gb, gc, res_map["retinanet"]["pred_boxes"][i], res_map["retinanet"]["pred_scores"][i], res_map["retinanet"]["pred_classes"][i], 0.20, 0.75)
        c_tp75, c_iou = _best_tp_count(gb, gc, res_map["cornernet"]["pred_boxes"][i], res_map["cornernet"]["pred_scores"][i], res_map["cornernet"]["pred_classes"][i], 0.20, 0.75)
        f_tp75, _ = _best_tp_count(gb, gc, res_map["fcos"]["pred_boxes"][i], res_map["fcos"]["pred_scores"][i], res_map["fcos"]["pred_classes"][i], 0.20, 0.75)
        r_tp50, _ = _best_tp_count(gb, gc, res_map["retinanet"]["pred_boxes"][i], res_map["retinanet"]["pred_scores"][i], res_map["retinanet"]["pred_classes"][i], 0.20, 0.50)
        return (c_tp75 - r_tp75) * 40.0 + (r_tp50 * 8.0) + (c_iou - r_iou) * 20.0 + f_tp75 * 5.0

    _pick(
        lambda i, gb, gc: 1 <= len(gc) <= 4
        and _best_tp_count(gb, gc, res_map["cornernet"]["pred_boxes"][i], res_map["cornernet"]["pred_scores"][i], res_map["cornernet"]["pred_classes"][i], 0.20, 0.75)[0]
        > _best_tp_count(gb, gc, res_map["retinanet"]["pred_boxes"][i], res_map["retinanet"]["pred_scores"][i], res_map["retinanet"]["pred_classes"][i], 0.20, 0.75)[0],
        _cn_reversal_score,
        lambda vid: f"IoU 75% #{vid}",
        "Tight-Box Flip",
        "Toggle IoU 0.50 → 0.75 above: CornerNet-Lite's stride-4 sub-pixel offsets hold TP while anchor-based RetinaNet flips to FP.",
    )

    # 2. Prominent car scene
    _pick(
        lambda i, gb, gc: 1 in gc.tolist() and 1 <= len(gc) <= 4,
        lambda i, gb, gc: (
            _best_tp_count(gb, gc, res_map["retinanet"]["pred_boxes"][i], res_map["retinanet"]["pred_scores"][i], res_map["retinanet"]["pred_classes"][i], 0.25, 0.50)[0] * 10
            + _best_tp_count(gb, gc, res_map["fcos"]["pred_boxes"][i], res_map["fcos"]["pred_scores"][i], res_map["fcos"]["pred_classes"][i], 0.25, 0.50)[0] * 10
            + (6 if 0 in gc.tolist() else 0)
            + (8 if float(np.min((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]))) >= 0.04 else -10)
        ),
        lambda vid: f"Car #{vid}",
        "Wide Aspect",
        "Wide 2:1 cars test RetinaNet's aspect-ratio anchors against FCOS distance regression and CornerNet TL/BR peaks.",
    )

    # 3. Clean dog portrait
    _pick(
        lambda i, gb, gc: 2 in gc.tolist() and len(gc) == 1,
        lambda i, gb, gc: (
            _best_tp_count(gb, gc, res_map["cornernet"]["pred_boxes"][i], res_map["cornernet"]["pred_scores"][i], res_map["cornernet"]["pred_classes"][i], 0.22, 0.75)[0] * 25
            + _best_tp_count(gb, gc, res_map["retinanet"]["pred_boxes"][i], res_map["retinanet"]["pred_scores"][i], res_map["retinanet"]["pred_classes"][i], 0.25, 0.50)[0] * 15
            + float(np.max((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]))) * 10
        ),
        lambda vid: f"Dog #{vid}",
        "Empty Corners",
        "Single-dog scene with bounding-box corners over background — ideal for inspecting CornerNet-Lite Corner Pooling heatmaps.",
    )

    # 4. Multi-class person + car or dog
    _pick(
        lambda i, gb, gc: len(set(gc.tolist())) >= 2 and 2 <= len(gc) <= 5,
        lambda i, gb, gc: (
            len(set(gc.tolist())) * 15
            + _best_tp_count(gb, gc, res_map["fcos"]["pred_boxes"][i], res_map["fcos"]["pred_scores"][i], res_map["fcos"]["pred_classes"][i], 0.22, 0.50)[0] * 8
            + _best_tp_count(gb, gc, res_map["retinanet"]["pred_boxes"][i], res_map["retinanet"]["pred_scores"][i], res_map["retinanet"]["pred_classes"][i], 0.22, 0.50)[0] * 8
        ),
        lambda vid: f"Street #{vid}",
        "Multi-Class",
        "Two or more VOC classes sharing one frame — compare how FCOS center-ness separates distinct class centers.",
    )

    # 5. Crowded recall scene (3+ objects)
    _pick(
        lambda i, gb, gc: len(gc) >= 3 and len(gc) <= 7,
        lambda i, gb, gc: (
            _best_tp_count(gb, gc, res_map["fcos"]["pred_boxes"][i], res_map["fcos"]["pred_scores"][i], res_map["fcos"]["pred_classes"][i], 0.18, 0.50)[0] * 15
            - _best_tp_count(gb, gc, res_map["retinanet"]["pred_boxes"][i], res_map["retinanet"]["pred_scores"][i], res_map["retinanet"]["pred_classes"][i], 0.18, 0.50)[0] * 4
            + len(gc) * 3
        ),
        lambda vid: f"Crowd #{vid}",
        "Recall Test",
        "Multiple overlapping objects highlight FCOS's higher Recall@50 (70.3%) when sliding the score threshold down.",
    )

    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VOC 2007 Studio JSON from bench_cache.")
    parser.add_argument("--benchmark-json", default="assets/benchmark_results.json")
    parser.add_argument("--output-json", default="web/data/voc2007_studio.json")
    args = parser.parse_args()

    bench_path = Path(args.benchmark_json)
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    cfg = bench["config"]
    classes = list(cfg["classes"])
    input_size = (int(cfg["input_shape"][0]), int(cfg["input_shape"][1]))
    n_tr = int(cfg["train_samples"])
    n_va = int(cfg["test_samples"])
    n_ep = int(cfg["epochs"])
    bs = int(cfg["batch_size"])
    lr = float(cfg["learning_rate"])
    alpha = float(cfg["backbone"].split("alpha=")[1].split(")")[0])
    fpn_ch = int(cfg["backbone"].split("FPN(")[1].split(")")[0])
    seed = int(cfg["seed"])

    cache_key = f"{n_tr}_{n_va}_{n_ep}_{bs}_{lr}_{alpha}_{fpn_ch}_{seed}"
    cache_dir = default_voc_cache_dir() / "bench_cache"

    res_map: dict[str, dict] = {}
    for algo in ("retinanet", "fcos", "cornernet"):
        pkl_path = cache_dir / f"res_{cache_key}_{algo}.pkl"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"Missing cached detector output: {pkl_path}")
        with pkl_path.open("rb") as f:
            res_map[algo] = pickle.load(f)

    # Assert parity against benchmark_results.json.
    for row in bench["results"]:
        k = row["key"]
        assert abs(res_map[k]["metrics"]["map_50"] - row["map_50"]) < 1e-6, f"mAP@50 mismatch for {k}"

    x_val, gt_b_val, gt_c_val, _, _, val_ids = load_voc2007_split(
        split="val",
        max_samples=n_va,
        image_size=input_size,
        classes=classes,
        max_objects=16,
        seed=seed + 100,
        return_ids=True,
    )

    gt_b_norm: list[np.ndarray] = []
    for boxes in gt_b_val:
        arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        if arr.shape[0] > 0:
            arr[:, [0, 2]] /= float(input_size[1])
            arr[:, [1, 3]] /= float(input_size[0])
        gt_b_norm.append(arr)

    flagship_idx = int(bench["showcase_scene"]["test_index"])
    curated = _curate_scenes(gt_b_norm, gt_c_val, val_ids, res_map, flagship_idx)

    scenes_out = []
    for meta in curated:
        i = meta["idx"]
        preds = {}
        for algo in ("retinanet", "fcos", "cornernet"):
            pb = res_map[algo]["pred_boxes"][i]
            ps = res_map[algo]["pred_scores"][i]
            pc = res_map[algo]["pred_classes"][i]
            keep = sorted(
                [k for k in range(len(ps)) if float(ps[k]) >= 0.12],
                key=lambda k: float(ps[k]),
                reverse=True,
            )[:12]
            preds[algo] = [
                {
                    "box": [round(float(v), 4) for v in pb[k]],
                    "score": round(float(ps[k]), 4),
                    "class_id": int(pc[k]),
                }
                for k in keep
            ]

        ctr_map = res_map["fcos"]["extras"]["p3_centerness"][i]
        tl_max = np.max(res_map["cornernet"]["extras"]["tl_heatmap"][i], axis=-1)
        br_max = np.max(res_map["cornernet"]["extras"]["br_heatmap"][i], axis=-1)

        scenes_out.append(
            {
                "id": val_ids[i],
                "test_index": int(i),
                "label": meta["label"],
                "tag": meta["tag"],
                "note": meta["note"],
                "image_uri": _image_to_jpeg_uri(x_val[i], quality=86),
                "gt_boxes": [[round(float(v), 4) for v in row] for row in gt_b_norm[i].tolist()],
                "gt_classes": [int(c) for c in gt_c_val[i].tolist()],
                "predictions": preds,
                "fcos_centerness": [[round(float(v), 2) for v in r] for r in ctr_map],
                "cornernet_tl": [[round(float(v), 2) for v in r] for r in tl_max],
                "cornernet_br": [[round(float(v), 2) for v in r] for r in br_max],
            }
        )

    anchor_sizes = [
        [20, 20], [14, 28], [28, 14],
        [32, 32], [23, 45], [45, 23],
        [48, 48], [34, 68], [68, 34],
        [72, 72], [51, 102], [102, 51],
        [96, 96], [68, 136], [136, 68],
        [128, 128], [96, 152], [152, 96],
    ]

    payload = {
        "config": cfg,
        "results": bench["results"],
        "loss_curves": bench["loss_curves"],
        "anchor_sizes": anchor_sizes,
        "steps": [8, 16, 32],
        "fcos_scale_ranges": [[0.0, 0.16], [0.16, 0.34], [0.34, 2.0]],
        "scenes": scenes_out,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Exported {len(scenes_out)} real VOC 2007 scenes to {out_path} ({out_path.stat().st_size:,} bytes)")
    for s in scenes_out:
        print(f"  - {s['label']} [{s['tag']}]: gt={len(s['gt_classes'])} classes={s['gt_classes']}")


if __name__ == "__main__":
    main()
