"""Shared GPU inference for online requests and recorded frames."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
import torch


def load(key, output=Path("outputs")):
    """Verify checkpoint integrity before constructing the detector."""
    root = os.environ.get("SIGMA_2D")
    if not root or not (Path(root) / "models.json").is_file():
        raise RuntimeError(
            "Set SIGMA_2D to the SIGMA perception2d directory containing models.json"
        )
    assets = Path(root).resolve()
    detector = str(assets / "detector")
    if detector not in sys.path:
        sys.path.insert(0, detector)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU inference requires CUDA. Check GPU_PYTHON and the PyTorch installation."
        )
    from core.setup import add_probabilistic_config
    from detectron2.config import get_cfg
    from detectron2.data import transforms as T
    from inference.inference_utils import build_predictor

    torch.set_num_threads(2)
    spec = json.loads((assets / "models.json").read_text())["models"][key]
    cfg = get_cfg()
    add_probabilistic_config(cfg)
    cfg.MODEL.ROI_BOX_HEAD.DROPOUT_RATE = cfg.MODEL.PROBABILISTIC_MODELING.DROPOUT_RATE
    cfg.merge_from_file(str(assets / "detector" / spec["config"]))
    cfg.merge_from_file(str(assets / "detector/configs/Inference/standard_nms.yaml"))
    weights = assets / spec["weights"]
    if hashlib.sha256(weights.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"Checkpoint digest mismatch: {weights}")
    cfg.MODEL.WEIGHTS = str(weights)
    cfg.OUTPUT_DIR = str(output / key)
    model = build_predictor(cfg)
    resize = T.ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST] * 2, cfg.INPUT.MAX_SIZE_TEST)
    labels = spec["classes"]
    count = labels.index("unknown_carla") if "unknown_carla" in labels else len(labels)

    @torch.no_grad()
    def detect(image):
        h, w = image.shape[:2]
        if cfg.INPUT.FORMAT == "RGB":
            image = image[:, :, ::-1]
        img = resize.get_transform(image).apply_image(image)
        t = torch.as_tensor(np.ascontiguousarray(img.transpose(2, 0, 1)), dtype=torch.float32)
        out = model([dict(image=t, height=h, width=w)]).to("cpu")
        prob = out.inter_feat.softmax(1)[:, :count].max(1).values
        return [
            dict(
                box=b,
                label=labels[c] if c < len(labels) else "OOD",
                msp=p,
                score=s,
                goc=g,
            )
            for b, c, p, s, g in zip(
                out.pred_boxes.tensor.tolist(),
                out.pred_classes.tolist(),
                prob.tolist(),
                out.scores.tolist(),
                out.complete_scores.tolist(),
            )
        ]

    return detect


def match(dets, xy):
    u, v = xy

    def distance(d):
        a, b, c, e = d["box"]
        w, h = c - a, e - b
        # Town06 matching uses pixels. Reject large boxes and allow 4 px horizontal
        # and 5 px vertical tolerance around the projected target.
        if w > 135 or h > 135 or not (a - 4 <= u <= c + 4 and b - 5 <= v <= e + 5):
            return 1e6
        return ((u - (a + c) / 2) / max(1, w)) ** 2 + ((v - (b + e) / 2) / max(1, h)) ** 2

    best = min(dets, key=distance, default=None)
    return best if best and distance(best) < 1 else None


def overlap(box, b):
    a = np.array(box)
    area = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return area / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - area)


def make_predictor(output=Path("outputs")):
    """Load the cloud models once, then reuse them for every request."""
    ckpt = os.environ.get("SAM_CHECKPOINT")
    if not ckpt or not Path(ckpt).is_file():
        raise RuntimeError("Set SAM_CHECKPOINT to the SAM ViT-H checkpoint file")
    from segment_anything import SamPredictor, sam_model_registry

    torch.backends.cuda.matmul.allow_tf32 = True
    cloud = load("cloud51", output)
    sam = SamPredictor(sam_model_registry["vit_h"](checkpoint=ckpt).eval().cuda())

    @torch.inference_mode()
    def predict(im, boxes):
        if im.shape[:2] not in ((720, 1080), (360, 640)):
            raise ValueError("Expected Town06 front frame or Town03 oblique crop")
        t = time.monotonic()
        crop = im.shape[:2] == (720, 1080)
        # Use the central 540 x 360 crop for Town06 detection. Restore its pixel
        # offset before comparing detections with prompts in the full image.
        dets = cloud(im[180:540, 270:810] if crop else im)
        for box in dets if crop else []:
            box["box"] = (np.asarray(box["box"]) + [270, 180, 270, 180]).tolist()
        t1 = time.monotonic()
        with torch.cuda.amp.autocast(dtype=torch.float16):
            sam.set_image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            # SAM rescales full-image xyxy pixel coordinates to its encoder input size.
            b = sam.transform.apply_boxes_torch(
                torch.as_tensor(boxes, device="cuda", dtype=torch.float32), im.shape[:2]
            )
            masks, quality, _ = sam.predict_torch(None, None, boxes=b, multimask_output=False)
        seg = masks[:, 0].cpu().numpy()
        q = quality[:, 0].cpu().numpy()
        result = []
        for box, m, score in zip(boxes, seg, q):

            def iou(d):
                return overlap(box, np.asarray(d["box"]))

            best = max(dets, key=iou, default=None)
            x, y, w, h = cv2.boundingRect(np.uint8(m))
            result.append(
                dict(
                    det=best,
                    iou=float(iou(best)) if best else 0.0,
                    quality=float(score),
                    area=int(m.sum()),
                    bbox=[x, y, w, h],
                )
            )
        return dict(targets=result, cloud_s=t1 - t, sam_s=time.monotonic() - t1), seg

    return predict
