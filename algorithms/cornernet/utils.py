"""CornerNet-Lite Gaussian heatmap target encoding and peak-pairing decoder."""

from __future__ import annotations

import math

import numpy as np

from algorithms.common.metrics import multiclass_nms


def gaussian_2d(height: int, width: int, cy: int, cx: int, sigma: float) -> np.ndarray:
    """Return a 2D unnormalized Gaussian centered at (cy, cx) with peak 1.0."""
    ys = np.arange(height, dtype=np.float32)[:, None]
    xs = np.arange(width, dtype=np.float32)[None, :]
    g = np.exp(-((ys - float(cy)) ** 2 + (xs - float(cx)) ** 2) / (2.0 * max(sigma, 1e-4) ** 2))
    return g.astype(np.float32)


def _splat_gaussian(heatmap: np.ndarray, cy: int, cx: int, radius: int) -> None:
    """In-place element-wise max splat of a 2D Gaussian onto a (H, W) heatmap channel."""
    h, w = heatmap.shape
    sigma = max((2 * radius + 1) / 6.0, 0.85)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    if y1 <= y0 or x1 <= x0:
        return
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    patch = np.exp(-((ys - float(cy)) ** 2 + (xs - float(cx)) ** 2) / (2.0 * sigma * sigma))
    np.maximum(heatmap[y0:y1, x0:x1], patch, out=heatmap[y0:y1, x0:x1])


def encode_cornernet_batch(
    gt_boxes_list: list[np.ndarray],
    gt_classes_list: list[np.ndarray],
    input_size: tuple[int, int],
    num_classes: int,
    stride: int = 4,
    max_objects: int = 8,
) -> dict[str, np.ndarray]:
    """Encode ground-truth boxes into CornerNet-Lite stride-4 training targets."""
    batch_size = len(gt_boxes_list)
    img_h, img_w = float(input_size[0]), float(input_size[1])
    hm_h = int(math.ceil(img_h / stride))
    hm_w = int(math.ceil(img_w / stride))

    tl_hm = np.zeros((batch_size, hm_h, hm_w, num_classes), dtype=np.float32)
    br_hm = np.zeros((batch_size, hm_h, hm_w, num_classes), dtype=np.float32)
    tl_idx = np.zeros((batch_size, max_objects, 2), dtype=np.int32)
    br_idx = np.zeros((batch_size, max_objects, 2), dtype=np.int32)
    tl_off = np.zeros((batch_size, max_objects, 2), dtype=np.float32)
    br_off = np.zeros((batch_size, max_objects, 2), dtype=np.float32)
    obj_mask = np.zeros((batch_size, max_objects), dtype=np.float32)

    for b in range(batch_size):
        boxes = np.asarray(gt_boxes_list[b], dtype=np.float32).reshape(-1, 4)
        classes = np.asarray(gt_classes_list[b], dtype=np.int32).reshape(-1)
        slot = 0
        for box, cls_id in zip(boxes, classes):
            if slot >= max_objects:
                break
            x1, y1, x2, y2 = box
            c = int(cls_id)
            if c < 0 or c >= num_classes or x2 <= x1 or y2 <= y1:
                continue

            fx1 = float(np.clip(x1 / stride, 0.0, hm_w - 1.001))
            fy1 = float(np.clip(y1 / stride, 0.0, hm_h - 1.001))
            fx2 = float(np.clip(x2 / stride, 0.0, hm_w - 1.001))
            fy2 = float(np.clip(y2 / stride, 0.0, hm_h - 1.001))

            ix1, iy1 = int(fx1), int(fy1)
            ix2, iy2 = int(fx2), int(fy2)
            box_side = min(fx2 - fx1, fy2 - fy1)
            radius = max(2, min(4, int(round(box_side * 0.25))))

            _splat_gaussian(tl_hm[b, :, :, c], iy1, ix1, radius)
            _splat_gaussian(br_hm[b, :, :, c], iy2, ix2, radius)

            tl_idx[b, slot] = [iy1, ix1]
            br_idx[b, slot] = [iy2, ix2]
            tl_off[b, slot] = [fx1 - ix1, fy1 - iy1]
            br_off[b, slot] = [fx2 - ix2, fy2 - iy2]
            obj_mask[b, slot] = 1.0
            slot += 1

    return {
        "tl_hm": tl_hm,
        "br_hm": br_hm,
        "tl_idx": tl_idx,
        "br_idx": br_idx,
        "tl_off": tl_off,
        "br_off": br_off,
        "obj_mask": obj_mask,
    }


def _peak_nms_2d(hm: np.ndarray) -> np.ndarray:
    """Keep strictly local 3x3 maxima on a (H, W) heatmap."""
    h, w = hm.shape
    padded = np.pad(hm, 1, mode="constant", constant_values=0.0)
    local_max = np.zeros_like(hm)
    for dy in range(3):
        for dx in range(3):
            np.maximum(local_max, padded[dy : dy + h, dx : dx + w], out=local_max)
    return np.where(hm == local_max, hm, 0.0)


def decode_cornernet(
    tl_out: np.ndarray,
    br_out: np.ndarray,
    num_classes: int,
    top_k: int = 12,
    score_thresh: float = 0.08,
    ae_dist_thresh: float = 1.0,
    iou_thresh: float = 0.45,
    max_detections: int = 50,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Decode batched CornerNet-Lite (tl_out, br_out) into normalized xyxy boxes."""
    tl_arr = np.asarray(tl_out, dtype=np.float32)
    br_arr = np.asarray(br_out, dtype=np.float32)
    batch_size, hm_h, hm_w, _ = tl_arr.shape

    out_boxes, out_scores, out_classes = [], [], []
    for b in range(batch_size):
        cand_boxes, cand_scores, cand_cls = [], [], []
        tl_hm_all = tl_arr[b, :, :, :num_classes]
        tl_off = tl_arr[b, :, :, num_classes : num_classes + 2]
        tl_emb = tl_arr[b, :, :, num_classes + 2]

        br_hm_all = br_arr[b, :, :, :num_classes]
        br_off = br_arr[b, :, :, num_classes : num_classes + 2]
        br_emb = br_arr[b, :, :, num_classes + 2]

        for c in range(num_classes):
            tl_peaks = _peak_nms_2d(tl_hm_all[:, :, c]).ravel()
            br_peaks = _peak_nms_2d(br_hm_all[:, :, c]).ravel()

            tl_order = np.argsort(-tl_peaks)[:top_k]
            br_order = np.argsort(-br_peaks)[:top_k]

            tl_order = [i for i in tl_order if tl_peaks[i] >= score_thresh * 0.5]
            br_order = [i for i in br_order if br_peaks[i] >= score_thresh * 0.5]
            if not tl_order or not br_order:
                continue

            for ti in tl_order:
                ty, tx = divmod(int(ti), hm_w)
                st = float(tl_peaks[ti])
                et = float(tl_emb[ty, tx])
                x1 = np.clip((tx + float(tl_off[ty, tx, 0])) / float(hm_w), 0.0, 1.0)
                y1 = np.clip((ty + float(tl_off[ty, tx, 1])) / float(hm_h), 0.0, 1.0)
                for bi in br_order:
                    by, bx = divmod(int(bi), hm_w)
                    sb = float(br_peaks[bi])
                    eb = float(br_emb[by, bx])
                    x2 = np.clip((bx + float(br_off[by, bx, 0])) / float(hm_w), 0.0, 1.0)
                    y2 = np.clip((by + float(br_off[by, bx, 1])) / float(hm_h), 0.0, 1.0)
                    if x2 <= x1 + 0.03 or y2 <= y1 + 0.03:
                        continue
                    emb_dist = abs(et - eb)
                    if emb_dist > ae_dist_thresh:
                        continue
                    pair_score = 0.5 * (st + sb) * math.exp(-0.5 * emb_dist)
                    if pair_score >= score_thresh:
                        cand_boxes.append([x1, y1, x2, y2])
                        cand_scores.append(pair_score)
                        cand_cls.append(c)

        if not cand_boxes:
            out_boxes.append(np.zeros((0, 4), dtype=np.float32))
            out_scores.append(np.zeros((0,), dtype=np.float32))
            out_classes.append(np.zeros((0,), dtype=np.int32))
        else:
            rb, rs, rc = multiclass_nms(
                np.array(cand_boxes, dtype=np.float32),
                np.array(cand_scores, dtype=np.float32),
                np.array(cand_cls, dtype=np.int32),
                iou_thresh=iou_thresh,
                score_thresh=score_thresh,
                max_detections=max_detections,
            )
            out_boxes.append(rb)
            out_scores.append(rs)
            out_classes.append(rc)

    return out_boxes, out_scores, out_classes
