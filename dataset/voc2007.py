"""Pascal VOC 2007 downloader, XML parser, balanced multi-class loader, and hflip helper."""

from __future__ import annotations

from pathlib import Path
import tarfile
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

VOC_SUBSET_CLASSES = ["person", "car", "dog"]
VOC2007_TRAINVAL_URL = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar"


def default_voc_cache_dir() -> Path:
    """Return the user-level cache directory outside the git repository."""
    return Path.home() / ".cache" / "object_detection_tf2" / "voc2007"


def download_voc2007(cache_dir: str | Path | None = None) -> Path:
    """Download and extract Pascal VOC 2007 trainval once into a local cache dir."""
    root = Path(cache_dir) if cache_dir is not None else default_voc_cache_dir()
    voc_dir = root / "VOCdevkit" / "VOC2007"
    if (voc_dir / "Annotations").is_dir() and (voc_dir / "JPEGImages").is_dir():
        return voc_dir

    root.mkdir(parents=True, exist_ok=True)
    tar_path = root / "VOCtrainval_06-Nov-2007.tar"
    part_path = root / "VOCtrainval_06-Nov-2007.tar.part"

    if not tar_path.is_file():
        print(f"Downloading Pascal VOC 2007 trainval to {tar_path} ...")
        req = urllib.request.Request(
            VOC2007_TRAINVAL_URL, headers={"User-Agent": "Object-Detection-tf2/1.0"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp, part_path.open("wb") as out:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            written = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                if total > 0 and written % (64 * 1024 * 1024) < len(chunk):
                    print(f"  {written / (1024 * 1024):.0f} / {total / (1024 * 1024):.0f} MB")
        part_path.replace(tar_path)

    print(f"Extracting {tar_path} ...")
    with tarfile.open(tar_path, "r") as tf_arc:
        tf_arc.extractall(root)

    if not (voc_dir / "Annotations").is_dir():
        raise RuntimeError(f"Expected VOC2007 directory missing after extract: {voc_dir}")
    return voc_dir


def parse_voc_xml(
    xml_path: str | Path,
    class_to_id: dict[str, int],
    keep_difficult: bool = False,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Parse one Pascal VOC XML annotation into 0-based float32 xyxy boxes and class IDs."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_node = root.find("size")
    if size_node is None:
        return 0, 0, np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    orig_w = int(float(size_node.findtext("width", "0")))
    orig_h = int(float(size_node.findtext("height", "0")))
    if orig_w <= 0 or orig_h <= 0:
        return 0, 0, np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    boxes: list[list[float]] = []
    classes: list[int] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in class_to_id:
            continue
        difficult = int(obj.findtext("difficult", "0") or 0)
        if difficult and not keep_difficult:
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        # Convert 1-based VOC pixel coordinates to 0-based and clip to image bounds.
        x1 = max(0.0, min(float(orig_w), float(bnd.findtext("xmin", "0")) - 1.0))
        y1 = max(0.0, min(float(orig_h), float(bnd.findtext("ymin", "0")) - 1.0))
        x2 = max(0.0, min(float(orig_w), float(bnd.findtext("xmax", "0")) - 1.0))
        y2 = max(0.0, min(float(orig_h), float(bnd.findtext("ymax", "0")) - 1.0))
        if x2 > x1 + 1.0 and y2 > y1 + 1.0:
            boxes.append([x1, y1, x2, y2])
            classes.append(int(class_to_id[name]))

    if not boxes:
        return orig_w, orig_h, np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return orig_w, orig_h, np.asarray(boxes, dtype=np.float32), np.asarray(classes, dtype=np.int32)


def _select_balanced_candidates(
    candidates: list[tuple[str, np.ndarray, np.ndarray]],
    num_classes: int,
    max_samples: int,
    seed: int,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Select up to max_samples deterministically, prioritizing rare classes & multi-class scenes."""
    rng = np.random.default_rng(seed)
    shuffled = [candidates[i] for i in rng.permutation(len(candidates))]

    # Rank classes from rarest to most common by image frequency.
    img_counts = [
        sum(1 for _id, _b, cs in shuffled if int(c) in cs.tolist()) for c in range(num_classes)
    ]
    rare_order = sorted(range(num_classes), key=lambda c: (img_counts[c], c))

    buckets: list[list[int]] = []
    for c in rare_order:
        buckets.append([idx for idx, (_id, _b, cs) in enumerate(shuffled) if c in cs.tolist()])
    multi_bucket = [
        idx for idx, (_id, _b, cs) in enumerate(shuffled) if len(set(cs.tolist())) >= 2
    ]
    # Round-robin: rare class -> next class -> multi-class scenes -> remaining classes.
    ordered_buckets = [buckets[0]] if buckets else []
    if len(buckets) > 1:
        ordered_buckets.append(buckets[1])
    if multi_bucket:
        ordered_buckets.append(multi_bucket)
    ordered_buckets.extend(buckets[2:])
    ordered_buckets.append(list(range(len(shuffled))))

    selected_idx: list[int] = []
    seen: set[int] = set()
    pointers = [0] * len(ordered_buckets)
    while len(selected_idx) < max_samples:
        progressed = False
        for bi, bucket in enumerate(ordered_buckets):
            while pointers[bi] < len(bucket) and bucket[pointers[bi]] in seen:
                pointers[bi] += 1
            if pointers[bi] < len(bucket):
                idx = bucket[pointers[bi]]
                pointers[bi] += 1
                seen.add(idx)
                selected_idx.append(idx)
                progressed = True
                if len(selected_idx) >= max_samples:
                    break
        if not progressed:
            break

    perm = rng.permutation(len(selected_idx))
    return [shuffled[selected_idx[i]] for i in perm]


def load_voc2007_split(
    split: str = "train",
    max_samples: int | None = 1200,
    image_size: tuple[int, int] = (160, 160),
    classes: list[str] | None = None,
    max_objects: int = 16,
    seed: int = 42,
    cache_dir: str | Path | None = None,
    return_ids: bool = False,
):
    """Load a Pascal VOC 2007 split resized to (H, W) with class-balanced sampling."""
    class_list = list(classes) if classes is not None else list(VOC_SUBSET_CLASSES)
    class_to_id = {name: i for i, name in enumerate(class_list)}
    voc_dir = download_voc2007(cache_dir=cache_dir)

    split_file = voc_dir / "ImageSets" / "Main" / f"{split}.txt"
    if not split_file.is_file():
        raise FileNotFoundError(f"Missing VOC split file: {split_file}")
    image_ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    img_h, img_w = int(image_size[0]), int(image_size[1])
    candidates: list[tuple[str, np.ndarray, np.ndarray]] = []
    for img_id in image_ids:
        xml_path = voc_dir / "Annotations" / f"{img_id}.xml"
        if not xml_path.is_file():
            continue
        ow, oh, boxes, cls_ids = parse_voc_xml(xml_path, class_to_id, keep_difficult=False)
        if ow <= 0 or oh <= 0 or boxes.shape[0] == 0:
            continue
        scaled = boxes.copy()
        scaled[:, [0, 2]] *= float(img_w) / float(ow)
        scaled[:, [1, 3]] *= float(img_h) / float(oh)
        keep = ((scaled[:, 2] - scaled[:, 0]) >= 6.0) & ((scaled[:, 3] - scaled[:, 1]) >= 6.0)
        if not np.any(keep):
            continue
        candidates.append((img_id, scaled[keep], cls_ids[keep]))

    if max_samples is not None and max_samples < len(candidates):
        selected = _select_balanced_candidates(candidates, len(class_list), int(max_samples), seed)
    else:
        rng = np.random.default_rng(seed)
        selected = [candidates[i] for i in rng.permutation(len(candidates))]

    n = len(selected)
    images = np.zeros((n, img_h, img_w, 3), dtype=np.float32)
    gt_boxes_list: list[np.ndarray] = []
    gt_classes_list: list[np.ndarray] = []
    padded_boxes = np.full((n, max_objects, 4), -1.0, dtype=np.float32)
    padded_classes = np.full((n, max_objects), -1, dtype=np.int32)
    selected_ids: list[str] = []

    for i, (img_id, boxes, cls_ids) in enumerate(selected):
        jpg_path = voc_dir / "JPEGImages" / f"{img_id}.jpg"
        with Image.open(jpg_path) as im:
            rgb = im.convert("RGB").resize((img_w, img_h), Image.Resampling.BILINEAR)
            images[i] = np.asarray(rgb, dtype=np.float32) / 255.0
        gt_boxes_list.append(boxes.astype(np.float32))
        gt_classes_list.append(cls_ids.astype(np.int32))
        k = min(boxes.shape[0], max_objects)
        padded_boxes[i, :k] = boxes[:k]
        padded_classes[i, :k] = cls_ids[:k]
        selected_ids.append(img_id)

    if return_ids:
        return images, gt_boxes_list, gt_classes_list, padded_boxes, padded_classes, selected_ids
    return images, gt_boxes_list, gt_classes_list, padded_boxes, padded_classes


def append_horizontal_flips(data_tuple: tuple, image_size: tuple[int, int]) -> tuple:
    """Double a detection split by appending horizontally flipped images and boxes."""
    images, gt_boxes_list, gt_classes_list, padded_boxes, padded_classes = data_tuple[:5]
    img_w = float(image_size[1])

    flipped_imgs = np.ascontiguousarray(images[:, :, ::-1, :])
    out_imgs = np.concatenate([images, flipped_imgs], axis=0)

    out_gt_b = list(gt_boxes_list)
    out_gt_c = list(gt_classes_list)
    for boxes, cls_ids in zip(gt_boxes_list, gt_classes_list):
        fb = boxes.copy()
        if fb.shape[0] > 0:
            x1 = img_w - boxes[:, 2]
            x2 = img_w - boxes[:, 0]
            fb[:, 0] = np.clip(x1, 0.0, img_w)
            fb[:, 2] = np.clip(x2, 0.0, img_w)
        out_gt_b.append(fb)
        out_gt_c.append(cls_ids.copy())

    flip_pad_b = padded_boxes.copy()
    valid = padded_classes >= 0
    if np.any(valid):
        vx1 = img_w - padded_boxes[valid, 2]
        vx2 = img_w - padded_boxes[valid, 0]
        flip_pad_b[valid, 0] = np.clip(vx1, 0.0, img_w)
        flip_pad_b[valid, 2] = np.clip(vx2, 0.0, img_w)
    out_pad_b = np.concatenate([padded_boxes, flip_pad_b], axis=0)
    out_pad_c = np.concatenate([padded_classes, padded_classes.copy()], axis=0)
    return out_imgs, out_gt_b, out_gt_c, out_pad_b, out_pad_c
