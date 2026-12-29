"""Run the VOC-trained detector on COCO-Mix and evaluate ODCT."""
import subprocess
import sys
from pathlib import Path

import numpy as np

from coco_mix import load_mixed, match_records, split_matches
from odct import evaluate

ROOT = Path(__file__).resolve().parent
DETECTION = ROOT / "detection"
CONFIG = "VOC-Detection/faster-rcnn/UnSniffer_bs16_4gpu"
TRAINING = DETECTION / "data" / CONFIG / "random_seed_0"


def calibrate_voc():
    options = ["--dataset-dir", str(ROOT / "VOC"), "--config-file", CONFIG + ".yaml",
               "--inference-config", "Inference/standard_nms.yaml"]
    subprocess.run([sys.executable, "apply_net.py", *options, "--test-dataset",
                    "voc_completely_annotation_pretest", "--random-seed", "0",
                    "--pretest", "True"], cwd=DETECTION, check=True)
    for script in ("grid_traverse.py", "energy_thresh.py"):
        subprocess.run([sys.executable, script, *options], cwd=DETECTION / "evaluator", check=True)


def predict(images):
    sys.path.insert(0, str(DETECTION))
    import torch
    from core.setup import add_probabilistic_config
    from detectron2.config import get_cfg
    from detectron2.data import transforms as T
    from detectron2.data.detection_utils import read_image
    from inference.inference_utils import build_predictor
    from tqdm import tqdm

    torch.set_num_threads(4)
    cfg = get_cfg()
    add_probabilistic_config(cfg)
    cfg.merge_from_file(str(DETECTION / "configs" / (CONFIG + ".yaml")))
    cfg.merge_from_file(str(DETECTION / "configs/Inference/standard_nms.yaml"))
    cfg.MODEL.ROI_BOX_HEAD.DROPOUT_RATE = 0.0
    cfg.MODEL.WEIGHTS = str(TRAINING / "model_final.pth")
    cfg.OUTPUT_DIR = str(TRAINING)
    detector = build_predictor(cfg)
    resize = T.ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST] * 2, cfg.INPUT.MAX_SIZE_TEST)
    for image in tqdm(images):
        path = ROOT / "COCO/val2017" / image["file_name"]
        rgb = read_image(str(path), format=cfg.INPUT.FORMAT)
        h, w = rgb.shape[:2]
        pixels = resize.get_transform(rgb).apply_image(rgb)
        tensor = torch.as_tensor(np.ascontiguousarray(pixels.transpose(2, 0, 1)), dtype=torch.float32)
        with torch.no_grad():
            out = detector([{"image": tensor, "height": h, "width": w}]).to("cpu")
        boxes = out.pred_boxes.tensor.numpy().copy()
        boxes[:, 2:] -= boxes[:, :2]
        scores = out.pred_cls_probs[:, :cfg.MODEL.ROI_HEADS.NUM_CLASSES].max(1).values
        for box, label, score in zip(boxes, out.pred_classes.tolist(), scores.tolist()):
            yield dict(image_id=image["id"], bbox=box, confidence=score,
                       category_id=81 if label == 81 else label + 1)


if __name__ == "__main__":
    if not (TRAINING / "model_final.pth").exists():
        sys.exit("Run bash detection/run_voc_training.sh first.")
    dataset, val, test = load_mixed(ROOT / "COCO")
    calibrate_voc()
    records = match_records(dataset, predict(dataset["images"]))
    data = split_matches(records, val, test)
    np.savez_compressed(TRAINING / "matched.npz", **data)
    evaluate(data)
