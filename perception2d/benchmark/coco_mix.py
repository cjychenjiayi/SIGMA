"""Split COCO-Mix by image and match detections before semantic screening."""
import json
from collections import defaultdict

import numpy as np


def load_mixed(root, seed=0):
    annotations = root / "annotations"
    known, unknown = [json.loads((annotations / f"instances_val2017_mixed_{kind}.json").read_text())
                      for kind in ("ID", "OOD")]
    images = {i["id"]: i for i in known["images"]}
    if set(images) != {i["id"] for i in unknown["images"]}:
        raise ValueError("Inconsistent COCO-Mix image lists")
    merged = [ann for source in (known, unknown) for ann in source["annotations"]
              if ann["image_id"] in images and not ann.get("iscrowd", 0)]
    # Stratify by presence of ID/OOD objects, splitting whole images, never boxes.
    groups = defaultdict(list)
    presence = defaultdict(set)
    for ann in merged:
        presence[ann["image_id"]].add(ann["category_id"] == 81)
    for image_id in sorted(images):
        groups[tuple(sorted(presence[image_id]))].append(image_id)
    rng = np.random.RandomState(seed)
    val, test = [], []
    for ids in groups.values():
        shuffled = list(rng.permutation(ids))
        cut = len(shuffled) // 2
        val.extend(int(i) for i in shuffled[:cut])
        test.extend(int(i) for i in shuffled[cut:])
    return {"images": list(images.values()), "annotations": merged}, set(val), set(test)


def xyxy(boxes):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4).copy()
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def box_iou(a, b):
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    wh = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]))
    intersection = wh.prod(2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(1)
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-12)


def match_records(dataset, predictions, iou_threshold=0.5):
    """One-to-one class-agnostic matching, highest IoU first, independent of confidence."""
    gt, pred = defaultdict(list), defaultdict(list)
    for ann in dataset["annotations"]:
        gt[ann["image_id"]].append(ann)
    for row in predictions:
        pred[row["image_id"]].append(row)
    records = []
    for image in dataset["images"]:
        image_id = image["id"]
        truth, detections = gt[image_id], pred[image_id]
        overlap = box_iou(xyxy([a["bbox"] for a in truth]), xyxy([a["bbox"] for a in detections]))
        g, p = np.where(overlap >= iou_threshold)
        order = np.argsort(-overlap[g, p], kind="stable")
        used_g, used_p = set(), set()
        for index in order:
            gi, pi = int(g[index]), int(p[index])
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi); used_p.add(pi)
            unknown = truth[gi]["category_id"] == 81
            records.append((image_id, detections[pi]["confidence"], unknown,
                            detections[pi]["category_id"] == 81))
    return records


def split_matches(records, val, test):
    image, score, unknown, flagged = map(np.asarray, zip(*records))
    result = {}
    for name, ids in [("val", val), ("test", test)]:
        mask = np.isin(image, list(ids))
        result[name + "_image"] = image[mask]
        result[name + "_confidence"] = score[mask]
        result[name + "_ood"] = unknown[mask]
    result["flagged"] = flagged[np.isin(image, list(test))]
    return result
