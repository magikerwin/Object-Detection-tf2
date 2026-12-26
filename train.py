"""End-to-end training and mAP evaluation CLI for RetinaNet, FCOS, and CornerNet-Lite."""

from __future__ import annotations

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
from algorithms.fcos.utils import decode_fcos, encode_fcos_batch
from algorithms.retinanet.losses import get_losses as get_retinanet_losses
from algorithms.retinanet.model import getRetinaNetModel
from algorithms.retinanet.utils import decode as decode_retinanet
from algorithms.retinanet.utils import get_encode_func
from dataset.synthetic import generate_detection_split
from dataset.utils import load_yaml

FLAGS = flags.FLAGS
flags.DEFINE_string("cfg_path", "./cfg/toy.yaml", "Path to YAML config file.")
flags.DEFINE_enum("algo", "retinanet", ["retinanet", "fcos", "cornernet"], "Detector algorithm.")
flags.DEFINE_integer("epochs", None, "Optional override for training epochs.")
flags.DEFINE_string("backbone_weights", None, "Override backbone weights ('imagenet' or 'none').")
flags.DEFINE_integer("seed", 42, "Random seed.")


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


def train_and_evaluate(
    algo: str,
    cfg: dict,
    train_data: tuple,
    val_data: tuple,
    epochs: int,
    backbone_weights: str | None = "imagenet",
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Train one detector and return metrics, timings, loss curves, and sample predictions."""
    keras.utils.set_random_seed(seed)
    np.random.seed(seed)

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

    x_train, gt_b_tr, gt_c_tr, pad_b_tr, pad_c_tr = train_data
    x_val, gt_b_val, gt_c_val, _, _ = val_data
    val_gt_norm = _normalize_gt_boxes(gt_b_val, input_size)

    optimizer = keras.optimizers.Adam(learning_rate=lr)
    n_train = int(x_train.shape[0])
    rng = np.random.default_rng(seed)

    if algo == "retinanet":
        num_anchors = len(anchor_sizes) // len(steps)
        priors = prior_box(input_size, steps, anchor_sizes)
        encode_fn = get_encode_func(input_size, priors, match_thresh, ignore_thresh)
        model = getRetinaNetModel(
            input_shape, num_anchors, num_classes, weights_decay=wd, backbone_weights=backbone_weights
        )
        # Pre-encode static synthetic targets once for crisp CPU training speed.
        y_enc = np.stack(
            [encode_fn(pad_b_tr[i], pad_c_tr[i]).numpy() for i in range(n_train)], axis=0
        )

        @tf.function
        def step_fn(xb, yb):
            with tf.GradientTape() as tape:
                preds = model(xb, training=True)
                l_loc, l_cls = get_retinanet_losses(yb, preds, num_classes)
                total = l_loc + l_cls
            grads = tape.gradient(total, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            return total, l_loc, l_cls

        loss_history = []
        for ep in range(epochs):
            order = rng.permutation(n_train)
            ep_losses = []
            for s in range(0, n_train, batch_size):
                idx = order[s : s + batch_size]
                tot, _, _ = step_fn(tf.constant(x_train[idx]), tf.constant(y_enc[idx]))
                ep_losses.append(float(tot.numpy()))
            mean_l = float(np.mean(ep_losses))
            loss_history.append(round(mean_l, 4))
            if verbose:
                print(f"[retinanet] epoch {ep + 1:02d}/{epochs} loss={mean_l:.4f}")

        t0 = time.perf_counter()
        raw_preds = model(tf.constant(x_val), training=False)
        boxes_b, probs_b = decode_retinanet(raw_preds, priors, num_classes=num_classes)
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
            input_shape, num_classes, weights_decay=wd, backbone_weights=backbone_weights
        )
        y_levels = encode_fcos_batch(gt_b_tr, gt_c_tr, input_size, strides=tuple(steps))

        @tf.function
        def step_fn(xb, t0, t1, t2):
            with tf.GradientTape() as tape:
                preds = model(xb, training=True)
                l_cls, l_giou, l_ctr = get_fcos_losses(
                    [t0, t1, t2], preds, num_classes, input_size, strides=tuple(steps)
                )
                total = l_cls + 2.0 * l_giou + l_ctr
            grads = tape.gradient(total, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            return total, l_cls, l_giou, l_ctr

        loss_history = []
        for ep in range(epochs):
            order = rng.permutation(n_train)
            ep_losses = []
            for s in range(0, n_train, batch_size):
                idx = order[s : s + batch_size]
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
                print(f"[fcos] epoch {ep + 1:02d}/{epochs} loss={mean_l:.4f}")

        t0 = time.perf_counter()
        raw_preds = [p.numpy() for p in model(tf.constant(x_val), training=False)]
        pred_b_list, pred_s_list, pred_c_list = decode_fcos(
            raw_preds, input_size, num_classes, strides=tuple(steps), score_thresh=0.08, iou_thresh=0.45
        )
        infer_ms = ((time.perf_counter() - t0) * 1000.0) / float(x_val.shape[0])
        extras = {"p3_centerness": raw_preds[0][..., num_classes + 4]}

    elif algo == "cornernet":
        model = getCornerNetModel(
            input_shape, num_classes, weights_decay=wd, backbone_weights=backbone_weights
        )
        max_obj = int(cfg.get("max_num_objects", 4))
        cn_targets = encode_cornernet_batch(
            gt_b_tr, gt_c_tr, input_size, num_classes, stride=4, max_objects=max_obj
        )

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
                tl_out, br_out = model(xb, training=True)
                l_f, l_o, l_pull, l_push = get_cornernet_losses(tgt, tl_out, br_out, num_classes)
                total = l_f + l_o + 0.1 * l_pull + 0.1 * l_push
            grads = tape.gradient(total, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            return total, l_f, l_o, l_pull, l_push

        loss_history = []
        for ep in range(epochs):
            order = rng.permutation(n_train)
            ep_losses = []
            for s in range(0, n_train, batch_size):
                idx = order[s : s + batch_size]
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
                print(f"[cornernet] epoch {ep + 1:02d}/{epochs} loss={mean_l:.4f}")

        t0 = time.perf_counter()
        tl_p, br_p = [t.numpy() for t in model(tf.constant(x_val), training=False)]
        pred_b_list, pred_s_list, pred_c_list = decode_cornernet(
            tl_p, br_p, num_classes=num_classes, score_thresh=0.08, iou_thresh=0.45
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