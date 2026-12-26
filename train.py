"""End-to-end training and mAP evaluation CLI for RetinaNet, FCOS, and CornerNet-Lite."""

from __future__ import annotations

import math
from pathlib import Path
import pickle
import time

from absl import app, flags, logging
import numpy as np
import tensorflow as tf
from tensorflow import keras

from algorithms.common.metrics import evaluate_detections, multiclass_nms
from algorithms.common.utils import prior_box
from algorithms.cornernet.losses import get_cornernet_losses
from algorithms.cornernet.model import getCornerNetModel
from algorithms.cornernet.utils import decode_cornernet, encode_cornernet_batch
from algorithms.fcos.losses import get_fcos_losses
from algorithms.fcos.model import getFCOSModel
from algorithms.fcos.utils import DEFAULT_SCALE_RANGES, decode_fcos, encode_fcos_batch
from algorithms.retinanet.losses import get_losses as get_retinanet_losses
from algorithms.retinanet.model import getRetinaNetModel
from algorithms.retinanet.utils import decode as decode_retinanet
from algorithms.retinanet.utils import get_encode_func
from dataset.synthetic import generate_detection_split
from dataset.utils import load_yaml
from dataset.voc2007 import append_horizontal_flips, load_voc2007_split

FLAGS = flags.FLAGS
flags.DEFINE_string("cfg_path", "./cfg/toy.yaml", "Path to YAML config file.")
flags.DEFINE_enum("algo", "retinanet", ["retinanet", "fcos", "cornernet"], "Detector algorithm.")
flags.DEFINE_integer("epochs", None, "Optional override for training epochs.")
flags.DEFINE_string("backbone_weights", None, "Override backbone weights ('imagenet' or 'none').")
flags.DEFINE_integer("seed", 42, "Random seed.")


def _load_epoch_ckpt(
    ckpt_path: Path | None, train_net: keras.Model, optimizer: keras.optimizers.Optimizer
) -> tuple[int, list[float]]:
    if ckpt_path is None or not ckpt_path.is_file():
        return 0, []
    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)
    train_net.set_weights(ckpt["weights"])
    if ckpt.get("opt_vars"):
        optimizer.build(train_net.trainable_variables)
        if len(optimizer.variables) == len(ckpt["opt_vars"]):
            for var, arr in zip(optimizer.variables, ckpt["opt_vars"]):
                var.assign(arr)
    print(f"  Resuming from {ckpt_path.name} at epoch {int(ckpt['completed_epoch']) + 1}", flush=True)
    return int(ckpt["completed_epoch"]), list(ckpt["loss_history"])


def _save_epoch_ckpt(
    ckpt_path: Path | None,
    completed_epoch: int,
    loss_history: list[float],
    train_net: keras.Model,
    optimizer: keras.optimizers.Optimizer,
) -> None:
    if ckpt_path is None:
        return
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".tmp")
    payload = {
        "completed_epoch": int(completed_epoch),
        "loss_history": list(loss_history),
        "weights": train_net.get_weights(),
        "opt_vars": [v.numpy() for v in optimizer.variables],
    }
    with tmp_path.open("wb") as f:
        pickle.dump(payload, f)
    tmp_path.replace(ckpt_path)


def _normalize_gt_boxes(gt_boxes_list: list[np.ndarray], input_size: tuple[int, int]) -> list[np.ndarray]:
    h, w = float(input_size[0]), float(input_size[1])
    out = []
    for boxes in gt_boxes_list:
        arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        if arr.shape[0] > 0:
            arr[:, [0, 2]] /= w
            arr[:, [1, 3]] /= h
        out.append(arr)
    return out


def _extract_features_batched(
    extractor: keras.Model, x_images: np.ndarray, batch_size: int = 32
) -> list[np.ndarray]:
    """Run a frozen backbone once in batches and return pyramid feature numpy arrays."""
    buckets: list[list[np.ndarray]] | None = None
    n = int(x_images.shape[0])
    for start in range(0, n, batch_size):
        outs = extractor(tf.constant(x_images[start : start + batch_size]), training=False)
        if not isinstance(outs, (list, tuple)):
            outs = [outs]
        if buckets is None:
            buckets = [[] for _ in outs]
        for i, t in enumerate(outs):
            buckets[i].append(t.numpy())
    if buckets is None:
        return []
    return [np.concatenate(parts, axis=0) for parts in buckets]


def _predict_batched(
    model: keras.Model, x_images: np.ndarray, batch_size: int = 32
) -> list[np.ndarray]:
    """Run full end-to-end inference from raw RGB images in batches."""
    buckets: list[list[np.ndarray]] | None = None
    n = int(x_images.shape[0])
    for start in range(0, n, batch_size):
        outs = model(tf.constant(x_images[start : start + batch_size]), training=False)
        if not isinstance(outs, (list, tuple)):
            outs = [outs]
        if buckets is None:
            buckets = [[] for _ in outs]
        for i, t in enumerate(outs):
            buckets[i].append(t.numpy())
    if buckets is None:
        return []
    return [np.concatenate(parts, axis=0) for parts in buckets]


def train_and_evaluate(
    algo: str,
    cfg: dict,
    train_data: tuple,
    val_data: tuple,
    epochs: int,
    backbone_weights: str | None = "imagenet",
    seed: int = 42,
    precomputed_train_feats: list[np.ndarray] | None = None,
    epoch_ckpt_path: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    """Train one detector and return metrics, timings, loss curves, and sample predictions."""
    keras.utils.set_random_seed(seed)
    np.random.seed(seed)
    ckpt_path = Path(epoch_ckpt_path) if epoch_ckpt_path is not None else None

    input_shape = tuple(int(v) for v in cfg["input_shape"])
    input_size = (input_shape[0], input_shape[1])
    num_classes = int(cfg["num_classes"])
    batch_size = int(cfg.get("batch_size", 16))
    lr = float(cfg.get("learning_rate", 2e-3))
    wd = float(cfg.get("weights_decay", 1e-4))
    steps = [int(s) for s in cfg.get("steps", [8, 16, 32])]
    anchor_sizes = cfg.get("anchor_sizes", [[16, 16], [28, 28], [36, 36], [52, 52], [64, 64], [84, 84]])
    match_thresh = float(cfg.get("match_thresh", 0.45))
    ignore_thresh = float(cfg.get("ignore_thresh", 0.30))
    backbone_alpha = float(cfg.get("backbone_alpha", 0.35))
    fpn_channels = int(cfg.get("fpn_channels", 64))
    trainable_backbone = bool(cfg.get("trainable_backbone", False))
    max_obj = int(cfg.get("max_num_objects", 4))

    if cfg.get("augment_hflip", False):
        train_data = append_horizontal_flips(train_data, input_size)

    x_train, gt_b_tr, gt_c_tr, pad_b_tr, pad_c_tr = train_data
    x_val, gt_b_val, gt_c_val, _, _ = val_data
    val_gt_norm = _normalize_gt_boxes(gt_b_val, input_size)

    n_train = int(x_train.shape[0])
    total_steps = max(1, int(math.ceil(n_train / batch_size)) * max(1, epochs))
    if cfg.get("lr_schedule") == "cosine":
        lr_opt = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=lr, decay_steps=total_steps, alpha=0.05
        )
    else:
        lr_opt = lr
    optimizer = keras.optimizers.Adam(learning_rate=lr_opt, clipnorm=5.0)
    rng = np.random.default_rng(seed)
    epoch_orders = [rng.permutation(n_train) for _ in range(epochs)]

    def _resolve_train_net(full_model: keras.Model):
        feats = precomputed_train_feats
        if feats is None and backbone_weights == "imagenet" and not trainable_backbone:
            feats = _extract_features_batched(full_model.extractor, x_train, batch_size=32)
        if feats is not None:
            return full_model.head_model, feats
        return full_model, None

    if algo == "retinanet":
        num_anchors = len(anchor_sizes) // len(steps)
        priors = prior_box(input_size, steps, anchor_sizes)
        encode_fn = get_encode_func(input_size, priors, match_thresh, ignore_thresh)
        model = getRetinaNetModel(
            input_shape,
            num_anchors,
            num_classes,
            weights_decay=wd,
            backbone_weights=backbone_weights,
            trainable_backbone=trainable_backbone,
            backbone_alpha=backbone_alpha,
            fpn_channels=fpn_channels,
        )
        train_net, feats = _resolve_train_net(model)
        y_enc = np.stack(
            [encode_fn(pad_b_tr[i], pad_c_tr[i]).numpy() for i in range(n_train)], axis=0
        )

        if feats is not None:
            @tf.function
            def step_fn(c3, c4, c5, yb):
                with tf.GradientTape() as tape:
                    preds = train_net([c3, c4, c5], training=True)
                    l_loc, l_cls = get_retinanet_losses(yb, preds, num_classes)
                    reg = tf.add_n(train_net.losses) if train_net.losses else tf.constant(0.0)
                    total = 2.0 * l_loc + l_cls + reg
                grads = tape.gradient(total, train_net.trainable_variables)
                optimizer.apply_gradients(zip(grads, train_net.trainable_variables))
                return total, l_loc, l_cls
        else:
            @tf.function
            def step_fn(xb, yb):
                with tf.GradientTape() as tape:
                    preds = train_net(xb, training=True)
                    l_loc, l_cls = get_retinanet_losses(yb, preds, num_classes)
                    reg = tf.add_n(train_net.losses) if train_net.losses else tf.constant(0.0)
                    total = 2.0 * l_loc + l_cls + reg
                grads = tape.gradient(total, train_net.trainable_variables)
                optimizer.apply_gradients(zip(grads, train_net.trainable_variables))
                return total, l_loc, l_cls

        start_ep, loss_history = _load_epoch_ckpt(ckpt_path, train_net, optimizer)
        for ep in range(start_ep, epochs):
            order = epoch_orders[ep]
            ep_losses = []
            for s in range(0, n_train, batch_size):
                idx = order[s : s + batch_size]
                if feats is not None:
                    tot, _, _ = step_fn(
                        tf.constant(feats[0][idx]),
                        tf.constant(feats[1][idx]),
                        tf.constant(feats[2][idx]),
                        tf.constant(y_enc[idx]),
                    )
                else:
                    tot, _, _ = step_fn(tf.constant(x_train[idx]), tf.constant(y_enc[idx]))
                ep_losses.append(float(tot.numpy()))
            mean_l = float(np.mean(ep_losses))
            loss_history.append(round(mean_l, 4))
            if verbose:
                print(f"[retinanet] epoch {ep + 1:02d}/{epochs} loss={mean_l:.4f}", flush=True)
            if (ep + 1) % 3 == 0 or (ep + 1) == epochs:
                _save_epoch_ckpt(ckpt_path, ep + 1, loss_history, train_net, optimizer)

        t0 = time.perf_counter()
        raw_np = _predict_batched(model, x_val, batch_size=32)
        boxes_b, probs_b = decode_retinanet(
            [tf.constant(p) for p in raw_np], priors, num_classes=num_classes
        )
        boxes_np, probs_np = boxes_b.numpy(), probs_b.numpy()
        pred_b_list, pred_s_list, pred_c_list = [], [], []
        for i in range(x_val.shape[0]):
            cls_i = np.argmax(probs_np[i], axis=-1)
            scr_i = np.max(probs_np[i], axis=-1)
            rb, rs, rc = multiclass_nms(boxes_np[i], scr_i, cls_i, iou_thresh=0.45, score_thresh=0.08)
            pred_b_list.append(rb)
            pred_s_list.append(rs)
            pred_c_list.append(rc)
        infer_ms = ((time.perf_counter() - t0) * 1000.0) / float(x_val.shape[0])
        extras = {}

    elif algo == "fcos":
        model = getFCOSModel(
            input_shape,
            num_classes,
            weights_decay=wd,
            backbone_weights=backbone_weights,
            trainable_backbone=trainable_backbone,
            backbone_alpha=backbone_alpha,
            fpn_channels=fpn_channels,
        )
        train_net, feats = _resolve_train_net(model)
        scale_ranges = (
            tuple(tuple(float(v) for v in r) for r in cfg["fcos_scale_ranges"])
            if "fcos_scale_ranges" in cfg
            else DEFAULT_SCALE_RANGES
        )
        y_levels = encode_fcos_batch(
            gt_b_tr, gt_c_tr, input_size, strides=tuple(steps), scale_ranges=scale_ranges
        )

        if feats is not None:
            @tf.function
            def step_fn(c3, c4, c5, t0, t1, t2):
                with tf.GradientTape() as tape:
                    preds = train_net([c3, c4, c5], training=True)
                    l_cls, l_giou, l_ctr = get_fcos_losses(
                        [t0, t1, t2], preds, num_classes, input_size, strides=tuple(steps)
                    )
                    reg = tf.add_n(train_net.losses) if train_net.losses else tf.constant(0.0)
                    total = l_cls + 2.0 * l_giou + l_ctr + reg
                grads = tape.gradient(total, train_net.trainable_variables)
                optimizer.apply_gradients(zip(grads, train_net.trainable_variables))
                return total, l_cls, l_giou, l_ctr
        else:
            @tf.function
            def step_fn(xb, t0, t1, t2):
                with tf.GradientTape() as tape:
                    preds = train_net(xb, training=True)
                    l_cls, l_giou, l_ctr = get_fcos_losses(
                        [t0, t1, t2], preds, num_classes, input_size, strides=tuple(steps)
                    )
                    reg = tf.add_n(train_net.losses) if train_net.losses else tf.constant(0.0)
                    total = l_cls + 2.0 * l_giou + l_ctr + reg
                grads = tape.gradient(total, train_net.trainable_variables)
                optimizer.apply_gradients(zip(grads, train_net.trainable_variables))
                return total, l_cls, l_giou, l_ctr

        start_ep, loss_history = _load_epoch_ckpt(ckpt_path, train_net, optimizer)
        for ep in range(start_ep, epochs):
            order = epoch_orders[ep]
            ep_losses = []
            for s in range(0, n_train, batch_size):
                idx = order[s : s + batch_size]
                if feats is not None:
                    tot, _, _, _ = step_fn(
                        tf.constant(feats[0][idx]),
                        tf.constant(feats[1][idx]),
                        tf.constant(feats[2][idx]),
                        tf.constant(y_levels[0][idx]),
                        tf.constant(y_levels[1][idx]),
                        tf.constant(y_levels[2][idx]),
                    )
                else:
                    tot, _, _, _ = step_fn(
                        tf.constant(x_train[idx]),
                        tf.constant(y_levels[0][idx]),
                        tf.constant(y_levels[1][idx]),
                        tf.constant(y_levels[2][idx]),
                    )
                ep_losses.append(float(tot.numpy()))
            mean_l = float(np.mean(ep_losses))
            loss_history.append(round(mean_l, 4))
            if verbose:
                print(f"[fcos] epoch {ep + 1:02d}/{epochs} loss={mean_l:.4f}", flush=True)
            if (ep + 1) % 3 == 0 or (ep + 1) == epochs:
                _save_epoch_ckpt(ckpt_path, ep + 1, loss_history, train_net, optimizer)

        t0 = time.perf_counter()
        raw_preds = _predict_batched(model, x_val, batch_size=32)
        pred_b_list, pred_s_list, pred_c_list = decode_fcos(
            raw_preds, input_size, num_classes, strides=tuple(steps), score_thresh=0.08, iou_thresh=0.45
        )
        infer_ms = ((time.perf_counter() - t0) * 1000.0) / float(x_val.shape[0])
        extras = {"p3_centerness": raw_preds[0][..., num_classes + 4]}

    elif algo == "cornernet":
        model = getCornerNetModel(
            input_shape,
            num_classes,
            weights_decay=wd,
            backbone_weights=backbone_weights,
            trainable_backbone=trainable_backbone,
            backbone_alpha=backbone_alpha,
            fpn_channels=fpn_channels,
        )
        train_net, feats = _resolve_train_net(model)
        cn_targets = encode_cornernet_batch(
            gt_b_tr, gt_c_tr, input_size, num_classes, stride=4, max_objects=max_obj
        )

        if feats is not None:
            @tf.function
            def step_fn(c3, c4, c5, tl_hm, br_hm, tl_idx, br_idx, tl_off, br_off, obj_mask):
                tgt = {
                    "tl_hm": tl_hm,
                    "br_hm": br_hm,
                    "tl_idx": tl_idx,
                    "br_idx": br_idx,
                    "tl_off": tl_off,
                    "br_off": br_off,
                    "obj_mask": obj_mask,
                }
                with tf.GradientTape() as tape:
                    tl_out, br_out = train_net([c3, c4, c5], training=True)
                    l_f, l_o, l_pull, l_push = get_cornernet_losses(tgt, tl_out, br_out, num_classes)
                    reg = tf.add_n(train_net.losses) if train_net.losses else tf.constant(0.0)
                    total = l_f + l_o + 0.1 * l_pull + 0.1 * l_push + reg
                grads = tape.gradient(total, train_net.trainable_variables)
                optimizer.apply_gradients(zip(grads, train_net.trainable_variables))
                return total, l_f, l_o, l_pull, l_push
        else:
            @tf.function
            def step_fn(xb, tl_hm, br_hm, tl_idx, br_idx, tl_off, br_off, obj_mask):
                tgt = {
                    "tl_hm": tl_hm,
                    "br_hm": br_hm,
                    "tl_idx": tl_idx,
                    "br_idx": br_idx,
                    "tl_off": tl_off,
                    "br_off": br_off,
                    "obj_mask": obj_mask,
                }
                with tf.GradientTape() as tape:
                    tl_out, br_out = train_net(xb, training=True)
                    l_f, l_o, l_pull, l_push = get_cornernet_losses(tgt, tl_out, br_out, num_classes)
                    reg = tf.add_n(train_net.losses) if train_net.losses else tf.constant(0.0)
                    total = l_f + l_o + 0.1 * l_pull + 0.1 * l_push + reg
                grads = tape.gradient(total, train_net.trainable_variables)
                optimizer.apply_gradients(zip(grads, train_net.trainable_variables))
                return total, l_f, l_o, l_pull, l_push

        start_ep, loss_history = _load_epoch_ckpt(ckpt_path, train_net, optimizer)
        for ep in range(start_ep, epochs):
            order = epoch_orders[ep]
            ep_losses = []
            for s in range(0, n_train, batch_size):
                idx = order[s : s + batch_size]
                if feats is not None:
                    tot, _, _, _, _ = step_fn(
                        tf.constant(feats[0][idx]),
                        tf.constant(feats[1][idx]),
                        tf.constant(feats[2][idx]),
                        tf.constant(cn_targets["tl_hm"][idx]),
                        tf.constant(cn_targets["br_hm"][idx]),
                        tf.constant(cn_targets["tl_idx"][idx]),
                        tf.constant(cn_targets["br_idx"][idx]),
                        tf.constant(cn_targets["tl_off"][idx]),
                        tf.constant(cn_targets["br_off"][idx]),
                        tf.constant(cn_targets["obj_mask"][idx]),
                    )
                else:
                    tot, _, _, _, _ = step_fn(
                        tf.constant(x_train[idx]),
                        tf.constant(cn_targets["tl_hm"][idx]),
                        tf.constant(cn_targets["br_hm"][idx]),
                        tf.constant(cn_targets["tl_idx"][idx]),
                        tf.constant(cn_targets["br_idx"][idx]),
                        tf.constant(cn_targets["tl_off"][idx]),
                        tf.constant(cn_targets["br_off"][idx]),
                        tf.constant(cn_targets["obj_mask"][idx]),
                    )
                ep_losses.append(float(tot.numpy()))
            mean_l = float(np.mean(ep_losses))
            loss_history.append(round(mean_l, 4))
            if verbose:
                print(f"[cornernet] epoch {ep + 1:02d}/{epochs} loss={mean_l:.4f}", flush=True)
            if (ep + 1) % 3 == 0 or (ep + 1) == epochs:
                _save_epoch_ckpt(ckpt_path, ep + 1, loss_history, train_net, optimizer)

        t0 = time.perf_counter()
        tl_p, br_p = _predict_batched(model, x_val, batch_size=32)
        pred_b_list, pred_s_list, pred_c_list = decode_cornernet(
            tl_p,
            br_p,
            num_classes=num_classes,
            top_k=max(12, max_obj + 4),
            score_thresh=0.08,
            iou_thresh=0.45,
        )
        infer_ms = ((time.perf_counter() - t0) * 1000.0) / float(x_val.shape[0])
        extras = {
            "tl_heatmap": tl_p[..., :num_classes],
            "br_heatmap": br_p[..., :num_classes],
        }
    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    metrics = evaluate_detections(
        val_gt_norm, gt_c_val, pred_b_list, pred_s_list, pred_c_list, num_classes=num_classes
    )
    return {
        "algo": algo,
        "params": int(model.count_params()),
        "trainable_params": int(sum(np.prod(v.shape) for v in model.trainable_variables)),
        "infer_ms_per_img": round(infer_ms, 2),
        "loss_history": loss_history,
        "metrics": metrics,
        "pred_boxes": pred_b_list,
        "pred_scores": pred_s_list,
        "pred_classes": pred_c_list,
        "extras": extras,
    }


def main(_argv):
    cfg = load_yaml(FLAGS.cfg_path)
    logging.info("TF Version: %s", tf.__version__)
    input_size = (int(cfg["input_shape"][0]), int(cfg["input_shape"][1]))
    max_obj = int(cfg.get("max_num_objects", 4))
    epochs = int(FLAGS.epochs) if FLAGS.epochs is not None else int(cfg.get("epochs", 8))

    bw = FLAGS.backbone_weights if FLAGS.backbone_weights is not None else cfg.get("backbone_weights", "imagenet")
    if isinstance(bw, str) and bw.lower() == "none":
        bw = None

    if cfg.get("dataset") == "voc2007":
        classes = list(cfg.get("classes", ["person", "car", "dog"]))
        train_data = load_voc2007_split(
            split="train",
            max_samples=int(cfg.get("train_samples", 1200)),
            image_size=input_size,
            classes=classes,
            max_objects=max_obj,
            seed=FLAGS.seed,
        )
        val_data = load_voc2007_split(
            split="val",
            max_samples=int(cfg.get("val_samples", 300)),
            image_size=input_size,
            classes=classes,
            max_objects=max_obj,
            seed=FLAGS.seed + 100,
        )
    else:
        train_data = generate_detection_split(
            int(cfg.get("train_samples", 256)), image_size=input_size, max_objects=max_obj, seed=FLAGS.seed
        )
        val_data = generate_detection_split(
            int(cfg.get("val_samples", 64)), image_size=input_size, max_objects=max_obj, seed=FLAGS.seed + 100
        )

    out = train_and_evaluate(
        algo=FLAGS.algo,
        cfg=cfg,
        train_data=train_data,
        val_data=val_data,
        epochs=epochs,
        backbone_weights=bw,
        seed=FLAGS.seed,
        verbose=True,
    )
    print(f"\n[{FLAGS.algo}] params={out['params']:,} infer={out['infer_ms_per_img']:.2f} ms/img")
    print("Metrics:", out["metrics"])


if __name__ == "__main__":
    app.run(main)