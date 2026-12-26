"""Deterministic 3-class multi-scale geometric object detection dataset generator."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf

SYNTHETIC_DET_CLASSES = ["circle", "rectangle", "triangle"]

# High-contrast, color-diverse palettes per class (with per-instance jitter).
_CLASS_PALETTES = {
    0: [(22, 130, 176), (14, 159, 149), (37, 99, 235)],   # circle (cool cyan/teal/blue)
    1: [(212, 68, 32), (217, 119, 6), (185, 45, 16)],     # rectangle (warm orange/amber)
    2: [(124, 58, 237), (16, 130, 72), (190, 24, 93)],    # triangle (violet/green/berry)
}


def _box_iou_single(box: list[float], others: list[list[float]]) -> float:
    if not others:
        return 0.0
    x1, y1, x2, y2 = box
    area_a = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
    best = 0.0
    for ox1, oy1, ox2, oy2 in others:
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
        area_b = max(ox2 - ox1, 0.0) * max(oy2 - oy1, 0.0)
        union = area_a + area_b - inter
        if union > 1e-6:
            best = max(best, inter / union)
    return best


def _render_scene(
    rng: np.random.Generator,
    image_size: tuple[int, int],
    max_objects: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one RGB float32 [0,1] scene containing 1..max_objects non-overlapping shapes."""
    h, w = int(image_size[0]), int(image_size[1])
    bg_tone = int(rng.integers(228, 246))
    bg = (bg_tone, bg_tone - 3, bg_tone - 9)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Subtle background distractor gridlines so detectors must learn shape boundaries.
    line_col = (bg_tone - 18, bg_tone - 20, bg_tone - 24)
    for g in range(16, w, 32):
        draw.line([(g, 0), (g, h)], fill=line_col, width=1)
    for g in range(16, h, 32):
        draw.line([(0, g), (w, g)], fill=line_col, width=1)

    n_obj = int(rng.integers(1, max_objects + 1))
    boxes: list[list[float]] = []
    classes: list[int] = []

    for _ in range(n_obj):
        placed = False
        for _attempt in range(30):
            # Multi-scale objects spanning P3 (16-24px), P4 (28-44px), and P5 (48-64px).
            bw = int(rng.integers(16, min(64, w - 12)))
            bh = int(rng.integers(16, min(64, h - 12)))
            x1 = int(rng.integers(4, w - bw - 4))
            y1 = int(rng.integers(4, h - bh - 4))
            x2 = x1 + bw
            y2 = y1 + bh
            cand = [float(x1), float(y1), float(x2), float(y2)]
            if _box_iou_single(cand, boxes) < 0.15:
                cls_id = int(rng.integers(0, len(SYNTHETIC_DET_CLASSES)))
                base = _CLASS_PALETTES[cls_id][int(rng.integers(0, 3))]
                color = tuple(int(np.clip(ch + rng.integers(-16, 17), 15, 240)) for ch in base)
                outline = tuple(max(0, ch - 38) for ch in color)

                if cls_id == 0:
                    # Circle / ellipse fills interior with rounded corners absent.
                    draw.ellipse([x1, y1, x2, y2], fill=color, outline=outline, width=2)
                elif cls_id == 1:
                    # Rectangle occupies all four bbox corners.
                    draw.rectangle([x1, y1, x2, y2], fill=color, outline=outline, width=2)
                else:
                    # Upright triangle: top-left & top-right bbox corners lie on empty background.
                    apex = ((x1 + x2) // 2, y1)
                    bl = (x1, y2)
                    br = (x2, y2)
                    draw.polygon([apex, br, bl], fill=color, outline=outline)
                    draw.line([apex, br, bl, apex], fill=outline, width=2)

                boxes.append(cand)
                classes.append(cls_id)
                placed = True
                break
        if not placed and not boxes:
            continue

    arr = np.asarray(img, dtype=np.float32) / 255.0
    noise = rng.normal(0.0, 0.015, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0.0, 1.0)
    return (
        arr,
        np.array(boxes, dtype=np.float32).reshape(-1, 4),
        np.array(classes, dtype=np.int32).reshape(-1),
    )


def generate_detection_split(
    n_samples: int,
    image_size: tuple[int, int] = (128, 128),
    max_objects: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """Generate deterministic multi-scale geometric detection split.

    Returns:
        ``(images, gt_boxes_list, gt_classes_list, padded_boxes, padded_classes)``
        where ``images`` is float32 ``(N, H, W, 3)`` in ``[0, 1]`` and padded
        arrays use ``-1`` sentinels matching ``dataset/tfrecord.py``.
    """
    rng = np.random.default_rng(seed)
    imgs = []
    gt_boxes_list: list[np.ndarray] = []
    gt_classes_list: list[np.ndarray] = []
    padded_boxes = np.full((n_samples, max_objects, 4), -1.0, dtype=np.float32)
    padded_classes = np.full((n_samples, max_objects), -1, dtype=np.int32)

    for i in range(n_samples):
        img, boxes, classes = _render_scene(rng, image_size=image_size, max_objects=max_objects)
        imgs.append(img)
        gt_boxes_list.append(boxes)
        gt_classes_list.append(classes)
        k = min(boxes.shape[0], max_objects)
        if k > 0:
            padded_boxes[i, :k] = boxes[:k]
            padded_classes[i, :k] = classes[:k]

    return (
        np.stack(imgs, axis=0).astype(np.float32),
        gt_boxes_list,
        gt_classes_list,
        padded_boxes,
        padded_classes,
    )


def write_synthetic_tfrecord(
    tfrecord_path: str | Path,
    n_samples: int = 32,
    image_size: tuple[int, int] = (128, 128),
    max_objects: int = 4,
    seed: int = 42,
) -> Path:
    """Serialize a synthetic detection split to TFRecord compatible with dataset/tfrecord.py."""
    out = Path(tfrecord_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs, boxes_list, classes_list, _, _ = generate_detection_split(
        n_samples=n_samples,
        image_size=image_size,
        max_objects=max_objects,
        seed=seed,
    )

    with tf.io.TFRecordWriter(str(out)) as writer:
        for i in range(n_samples):
            buf = io.BytesIO()
            Image.fromarray(np.clip(imgs[i] * 255.0, 0, 255).astype(np.uint8)).save(
                buf, format="JPEG", quality=95
            )
            example = tf.train.Example(
                features=tf.train.Features(
                    feature={
                        "image/name": tf.train.Feature(
                            bytes_list=tf.train.BytesList(value=[f"syn_{i:04d}.jpg".encode()])
                        ),
                        "image/encode": tf.train.Feature(
                            bytes_list=tf.train.BytesList(value=[buf.getvalue()])
                        ),
                        "label/bboxes": tf.train.Feature(
                            bytes_list=tf.train.BytesList(
                                value=[boxes_list[i].astype(np.float32).tobytes()]
                            )
                        ),
                        "label/classes": tf.train.Feature(
                            bytes_list=tf.train.BytesList(
                                value=[classes_list[i].astype(np.int32).tobytes()]
                            )
                        ),
                    }
                )
            )
            writer.write(example.SerializeToString())
    return out
