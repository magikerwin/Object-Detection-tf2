"""FCOS target encoding (center-sampling + scale assignment) and decoding."""

from __future__ import annotations

import math

import numpy as np

from algorithms.common.metrics import multiclass_nms

DEFAULT_STRIDES = (8, 16, 32)
DEFAULT_SCALE_RANGES = (
    (0.0, 0.22),   # P3/8: small objects
    (0.22, 0.45),  # P4/16: medium objects
    (0.45, 2.0),   # P5/32: large objects
)


def encode_fcos_batch(
    gt_boxes_list: list[np.ndarray],
    gt_classes_list: list[np.ndarray],
    input_size: tuple[int, int],
    strides: tuple[int, ...] = DEFAULT_STRIDES,
    scale_ranges: tuple[tuple[float, float], ...] = DEFAULT_SCALE_RANGES,
    center_radius: float = 1.5,
) -> list[np.ndarray]:
    """Encode a batch of ground-truth boxes into per-level FCOS targets.

    Each level target has shape ``(B, H_l, W_l, 6)`` with channels:
    ``[cls_id (0=bg, 1..C), l, t, r, b, centerness]`` in normalized [0, 1] coords.
    Ties among overlapping boxes at the same cell are broken by smallest box area.
    """
    batch_size = len(gt_boxes_list)
    img_h, img_w = float(input_size[0]), float(input_size[1])
    targets: list[np.ndarray] = []

    for stride, (lo, hi) in zip(strides, scale_ranges):
        hl = int(math.ceil(img_h / stride))
        wl = int(math.ceil(img_w / stride))
        lvl = np.zeros((batch_size, hl, wl, 6), dtype=np.float32)

        ys = ((np.arange(hl, dtype=np.float32) + 0.5) * stride) / img_h
        xs = ((np.arange(wl, dtype=np.float32) + 0.5) * stride) / img_w
        grid_x, grid_y = np.meshgrid(xs, ys)  # (H_l, W_l)

        rad_x = (center_radius * stride) / img_w
        rad_y = (center_radius * stride) / img_h

        for b in range(batch_size):
            boxes = np.asarray(gt_boxes_list[b], dtype=np.float32).reshape(-1, 4)
            classes = np.asarray(gt_classes_list[b], dtype=np.int32).reshape(-1)
            best_area = np.full((hl, wl), np.inf, dtype=np.float32)

            for box, cls_id in zip(boxes, classes):
                x1, y1, x2, y2 = box
                if cls_id < 0 or x2 <= x1 or y2 <= y1:
                    continue
                nx1, ny1 = np.clip(x1 / img_w, 0.0, 1.0), np.clip(y1 / img_h, 0.0, 1.0)
                nx2, ny2 = np.clip(x2 / img_w, 0.0, 1.0), np.clip(y2 / img_h, 0.0, 1.0)
                area = (nx2 - nx1) * (ny2 - ny1)
                bcx, bcy = 0.5 * (nx1 + nx2), 0.5 * (ny1 + ny2)

                l_dist = grid_x - nx1
                t_dist = grid_y - ny1
                r_dist = nx2 - grid_x
                b_dist = ny2 - grid_y

                inside_box = (l_dist > 0.0) & (t_dist > 0.0) & (r_dist > 0.0) & (b_dist > 0.0)
                # Ensure tiny boxes still receive at least the closest center cell.
                in_center = (np.abs(grid_x - bcx) <= rad_x) & (np.abs(grid_y - bcy) <= rad_y)
                max_side = np.maximum(np.maximum(l_dist, r_dist), np.maximum(t_dist, b_dist))
                in_scale = (max_side >= lo) & (max_side <= hi)

                mask = inside_box & in_center & in_scale & (area < best_area)
                if not np.any(mask):
                    # Fallback to the single closest cell inside the box if scale range excluded it.
                    if np.any(inside_box & in_scale):
                        dist2 = (grid_x - bcx) ** 2 + (grid_y - bcy) ** 2
                        dist2[~(inside_box & in_scale)] = np.inf
                        best_y, best_x = np.unravel_index(int(np.argmin(dist2)), (hl, wl))
                        if area < best_area[best_y, best_x]:
                            mask[best_y, best_x] = True

                if not np.any(mask):
                    continue

                lr_ratio = np.minimum(l_dist[mask], r_dist[mask]) / np.maximum(
                    np.maximum(l_dist[mask], r_dist[mask]), 1e-6
                )
                tb_ratio = np.minimum(t_dist[mask], b_dist[mask]) / np.maximum(
                    np.maximum(t_dist[mask], b_dist[mask]), 1e-6
                )
                ctr = np.sqrt(np.maximum(lr_ratio * tb_ratio, 0.0))

                best_area[mask] = area
                lvl[b, mask, 0] = float(int(cls_id) + 1)
                lvl[b, mask, 1] = l_dist[mask]
                lvl[b, mask, 2] = t_dist[mask]
                lvl[b, mask, 3] = r_dist[mask]
                lvl[b, mask, 4] = b_dist[mask]
                lvl[b, mask, 5] = ctr

        targets.append(lvl)
    return targets


def decode_fcos(
    preds: list[np.ndarray],
    input_size: tuple[int, int],
    num_classes: int,
    strides: tuple[int, ...] = DEFAULT_STRIDES,
    score_thresh: float = 0.08,
    iou_thresh: float = 0.45,
    max_detections: int = 50,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Decode batched FCOS outputs into per-image normalized boxes, scores, and classes."""
    batch_size = int(preds[0].shape[0])
    img_h, img_w = float(input_size[0]), float(input_size[1])

    all_boxes = [[] for _ in range(batch_size)]
    all_scores = [[] for _ in range(batch_size)]
    all_classes = [[] for _ in range(batch_size)]

    for pred, stride in zip(preds, strides):
        arr = np.asarray(pred, dtype=np.float32)
        _, hl, wl, _ = arr.shape
        ys = ((np.arange(hl, dtype=np.float32) + 0.5) * stride) / img_h
        xs = ((np.arange(wl, dtype=np.float32) + 0.5) * stride) / img_w
        grid_x, grid_y = np.meshgrid(xs, ys)

        cls_probs = arr[..., :num_classes]
        ltrb = arr[..., num_classes : num_classes + 4]
        ctr = np.clip(arr[..., num_classes + 4], 0.0, 1.0)

        for b in range(batch_size):
            scores_mat = np.sqrt(np.maximum(cls_probs[b] * ctr[b, ..., None], 0.0))
            best_cls = np.argmax(scores_mat, axis=-1)
            best_score = np.max(scores_mat, axis=-1)

            keep = best_score >= score_thresh
            if not np.any(keep):
                continue

            cx = grid_x[keep]
            cy = grid_y[keep]
            l_v, t_v, r_v, b_v = [ltrb[b, keep, k] for k in range(4)]
            boxes = np.stack(
                [
                    np.clip(cx - l_v, 0.0, 1.0),
                    np.clip(cy - t_v, 0.0, 1.0),
                    np.clip(cx + r_v, 0.0, 1.0),
                    np.clip(cy + b_v, 0.0, 1.0),
                ],
                axis=-1,
            )
            all_boxes[b].append(boxes)
            all_scores[b].append(best_score[keep])
            all_classes[b].append(best_cls[keep].astype(np.int32))

    out_boxes, out_scores, out_classes = [], [], []
    for b in range(batch_size):
        if not all_boxes[b]:
            out_boxes.append(np.zeros((0, 4), dtype=np.float32))
            out_scores.append(np.zeros((0,), dtype=np.float32))
            out_classes.append(np.zeros((0,), dtype=np.int32))
            continue
        rb, rs, rc = multiclass_nms(
            np.concatenate(all_boxes[b], axis=0),
            np.concatenate(all_scores[b], axis=0),
            np.concatenate(all_classes[b], axis=0),
            iou_thresh=iou_thresh,
            score_thresh=score_thresh,
            max_detections=max_detections,
        )
        out_boxes.append(rb)
        out_scores.append(rs)
        out_classes.append(rc)

    return out_boxes, out_scores, out_classes
