"""Shared object detection losses, multi-class NMS, and VOC/COCO mAP metrics."""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def bbox_iou_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (N, 4) and (M, 4) [xmin, ymin, xmax, ymax] arrays."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(rb - lt, 0.0)
    inter = wh[..., 0] * wh[..., 1]

    area_a = np.maximum(a[:, 2] - a[:, 0], 0.0) * np.maximum(a[:, 3] - a[:, 1], 0.0)
    area_b = np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-12, inter / np.maximum(union, 1e-12), 0.0)


def giou_loss(true_boxes: tf.Tensor, pred_boxes: tf.Tensor) -> tf.Tensor:
    """Compute element-wise Generalized IoU loss: 1 - GIoU for [N, 4] xyxy boxes."""
    t_x1, t_y1, t_x2, t_y2 = tf.unstack(tf.cast(true_boxes, tf.float32), axis=-1)
    p_x1, p_y1, p_x2, p_y2 = tf.unstack(tf.cast(pred_boxes, tf.float32), axis=-1)

    t_x2 = tf.maximum(t_x2, t_x1)
    t_y2 = tf.maximum(t_y2, t_y1)
    p_x2 = tf.maximum(p_x2, p_x1)
    p_y2 = tf.maximum(p_y2, p_y1)

    inter_x1 = tf.maximum(t_x1, p_x1)
    inter_y1 = tf.maximum(t_y1, p_y1)
    inter_x2 = tf.minimum(t_x2, p_x2)
    inter_y2 = tf.minimum(t_y2, p_y2)
    inter = tf.maximum(inter_x2 - inter_x1, 0.0) * tf.maximum(inter_y2 - inter_y1, 0.0)

    area_t = tf.maximum(t_x2 - t_x1, 0.0) * tf.maximum(t_y2 - t_y1, 0.0)
    area_p = tf.maximum(p_x2 - p_x1, 0.0) * tf.maximum(p_y2 - p_y1, 0.0)
    union = area_t + area_p - inter
    iou = inter / tf.maximum(union, 1e-7)

    enc_x1 = tf.minimum(t_x1, p_x1)
    enc_y1 = tf.minimum(t_y1, p_y1)
    enc_x2 = tf.maximum(t_x2, p_x2)
    enc_y2 = tf.maximum(t_y2, p_y2)
    enc_area = tf.maximum(enc_x2 - enc_x1, 0.0) * tf.maximum(enc_y2 - enc_y1, 0.0)

    giou = iou - (enc_area - union) / tf.maximum(enc_area, 1e-7)
    return 1.0 - giou


def multiclass_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    iou_thresh: float = 0.45,
    score_thresh: float = 0.08,
    max_detections: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run class-wise greedy Non-Maximum Suppression on candidate detections."""
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    c = np.asarray(classes, dtype=np.int32).reshape(-1)

    keep_mask = s >= score_thresh
    b, s, c = b[keep_mask], s[keep_mask], c[keep_mask]
    if b.shape[0] == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    out_boxes, out_scores, out_classes = [], [], []
    for cls_id in np.unique(c):
        idx = np.flatnonzero(c == cls_id)
        order = idx[np.argsort(-s[idx])]
        selected: list[int] = []
        while order.size > 0:
            cur = int(order[0])
            selected.append(cur)
            if order.size == 1:
                break
            rest = order[1:]
            ious = bbox_iou_np(b[cur : cur + 1], b[rest])[0]
            order = rest[ious <= iou_thresh]
        out_boxes.append(b[selected])
        out_scores.append(s[selected])
        out_classes.append(c[selected])

    res_b = np.concatenate(out_boxes, axis=0)
    res_s = np.concatenate(out_scores, axis=0)
    res_c = np.concatenate(out_classes, axis=0)

    if res_s.shape[0] > max_detections:
        top = np.argsort(-res_s)[:max_detections]
        res_b, res_s, res_c = res_b[top], res_s[top], res_c[top]
    return res_b, res_s, res_c


def _compute_ap_for_class(
    gt_boxes_per_img: list[np.ndarray],
    preds_all: list[tuple[float, int, np.ndarray]],
    iou_thresh: float,
) -> tuple[float, float]:
    """Compute continuous all-point interpolated AP and max recall for one class."""
    total_gt = sum(arr.shape[0] for arr in gt_boxes_per_img)
    if total_gt == 0:
        return 0.0, 0.0
    if not preds_all:
        return 0.0, 0.0

    preds_sorted = sorted(preds_all, key=lambda item: -item[0])
    matched = [np.zeros(arr.shape[0], dtype=bool) for arr in gt_boxes_per_img]

    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)

    for i, (_score, img_idx, pbox) in enumerate(preds_sorted):
        gt_b = gt_boxes_per_img[img_idx]
        if gt_b.shape[0] == 0:
            fp[i] = 1.0
            continue
        ious = bbox_iou_np(pbox[None, :], gt_b)[0]
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_thresh and not matched[img_idx][best_gt]:
            matched[img_idx][best_gt] = True
            tp[i] = 1.0
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for idx in range(mpre.size - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])

    changes = np.flatnonzero(mrec[1:] != mrec[:-1])
    ap = float(np.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1]))
    return ap, float(recalls[-1])


def evaluate_detections(
    gt_boxes_list: list[np.ndarray],
    gt_classes_list: list[np.ndarray],
    pred_boxes_list: list[np.ndarray],
    pred_scores_list: list[np.ndarray],
    pred_classes_list: list[np.ndarray],
    num_classes: int,
) -> dict:
    """Evaluate mAP@50, mAP@75, COCO-style mAP@50:95, per-class AP@50, and Recall@50."""
    thresholds = np.round(np.arange(0.50, 0.96, 0.05), 2)
    n_imgs = len(gt_boxes_list)

    per_class_ap50: dict[int, float] = {}
    per_class_rec50: dict[int, float] = {}
    map_per_thresh: list[float] = []

    gt_by_cls: list[list[np.ndarray]] = []
    pred_by_cls: list[list[tuple[float, int, np.ndarray]]] = []
    present_classes: list[int] = []

    for c in range(num_classes):
        g_list = []
        for img_idx in range(n_imgs):
            gb = np.asarray(gt_boxes_list[img_idx], dtype=np.float64).reshape(-1, 4)
            gc = np.asarray(gt_classes_list[img_idx], dtype=np.int32).reshape(-1)
            g_list.append(gb[gc == c])
        gt_by_cls.append(g_list)
        if sum(arr.shape[0] for arr in g_list) > 0:
            present_classes.append(c)

        p_list: list[tuple[float, int, np.ndarray]] = []
        for img_idx in range(n_imgs):
            pb = np.asarray(pred_boxes_list[img_idx], dtype=np.float64).reshape(-1, 4)
            ps = np.asarray(pred_scores_list[img_idx], dtype=np.float64).reshape(-1)
            pc = np.asarray(pred_classes_list[img_idx], dtype=np.int32).reshape(-1)
            for k in np.flatnonzero(pc == c):
                p_list.append((float(ps[k]), img_idx, pb[k]))
        pred_by_cls.append(p_list)

    for th in thresholds:
        aps = []
        for c in present_classes:
            ap, rec = _compute_ap_for_class(gt_by_cls[c], pred_by_cls[c], float(th))
            aps.append(ap)
            if abs(float(th) - 0.50) < 1e-6:
                per_class_ap50[c] = round(ap, 4)
                per_class_rec50[c] = round(rec, 4)
        map_per_thresh.append(float(np.mean(aps)) if aps else 0.0)

    idx_50 = 0
    idx_75 = int(np.argmin(np.abs(thresholds - 0.75)))
    return {
        "map_50": round(map_per_thresh[idx_50], 4),
        "map_75": round(map_per_thresh[idx_75], 4),
        "map_50_95": round(float(np.mean(map_per_thresh)), 4),
        "mean_recall_50": round(
            float(np.mean(list(per_class_rec50.values()))) if per_class_rec50 else 0.0, 4
        ),
        "per_class_ap50": {str(k): v for k, v in per_class_ap50.items()},
    }
