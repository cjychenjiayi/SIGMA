import json
import cv2
import os
from pathlib import Path
from bbox_classify_utils import resize_bboxes
from check_intersection import check_iou, check_inside
import math
import tqdm
import concurrent.futures
import argparse

def check_for_invalid_values(data):
    if isinstance(data, dict):
        for value in data.values():
            if check_for_invalid_values(value) is None:
                return None
    elif isinstance(data, list):
        for item in data:
            if check_for_invalid_values(item) is None:
                return None
    elif isinstance(data, float):
        if math.isnan(data) or math.isinf(data):
            return None
    return data

def draw_bounding_boxes(image, bbox_list, color=(0, 0, 255), thickness=2):
    for bbox in bbox_list:
        x_min, y_min, x_max, y_max = bbox
        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, thickness)
    return image
def cal_dis(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def process_json_and_validate(bbox_data, image_path, seg_image_path, vehicle_loc, output_image_path=None):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)
    if not Path(seg_image_path).is_file():
        raise FileNotFoundError(seg_image_path)
    height, width = image.shape[:2]
    validations = []
    real_bbox = []
    category = []
    real_category = []
    dist_and_orient = []
    flag = False
    for obj in bbox_data:
        bbox = obj['bbox']
        cat = 0 if str(obj["id"]).startswith("vehicle") else 1
        loc = obj["location"]
        obj_orient = obj["related_orient"] if "related_orient" in obj else None
        x_min, y_min, x_max, y_max = map(int, [bbox['x_min'], bbox['y_min'], bbox['x_max'], bbox['y_max']])
        bbox = [x_min, y_min, x_max, y_max]
        is_available = check_inside(bbox, width, height)
        if is_available == 0:
            continue
        if is_available == -1:
            flag = True
            break
        bbox = [max(0, x_min), max(0, y_min), min(width, x_max), min(height, y_max)]
        category.append(cat)
        real_category.append(obj["id"])
        real_bbox.append(bbox)
        dist_and_orient.append([cal_dis(loc, vehicle_loc), obj_orient])
    if flag:
        return []
    category, real_bbox = resize_bboxes(seg_image_path, real_bbox, category)
    for bbox, cat, real_cat, distandorient in zip(real_bbox, category, real_category, dist_and_orient):
        if cat != -1:
            validations.append(
                {
                    "bbox": bbox,
                    "category": cat,
                    "real_cat": real_cat,
                    "dist": distandorient[0],
                    "orient": distandorient[1]
                }
            )
    validations = check_iou(validations)
    if output_image_path is not None:
        image = cv2.imread(image_path)
        image_with_bboxes = draw_bounding_boxes(image, [obj['bbox'] for obj in validations], color=(0, 255, 0), thickness=3)
        cv2.imwrite(output_image_path, image_with_bboxes)
    return validations

def find_path(json_path):
    path = Path(json_path)
    return tuple(str(path.parent.parent / kind / path.with_suffix(".png").name)
                 for kind in ("rgb", "seg"))

def process_session(folder):
    """Keep valid frames more than two metres apart, in capture order."""
    frames = sorted(folder.glob("*.json"), key=lambda p: (len(p.name), p.name))
    result = []
    for path in frames:
        data = check_for_invalid_values(json.loads(path.read_text()))
        if data is None:
            continue
        pose, objects = data
        loc = pose["vehicle_location"]
        if result and cal_dis(result[-1]["loc"], loc) <= 2.0:
            continue
        boxes = process_json_and_validate(objects, *find_path(path), loc)
        if boxes:
            result.append(dict(path=str(path), loc=loc, bbox=boxes, yaw=pose.get("vehicle_rotation")))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path, help="Roots containing map/session/data directories")
    roots = parser.parse_args().folders
    sessions = {}
    for root in roots:
        for folder in sorted(root.glob("*/*/data")):
            if not folder.is_dir():
                continue
            key = (folder.parent.parent.name, folder.parent.name)
            if key in sessions:
                parser.error(f"Duplicate map and session: {key}")
            sessions[key] = folder
    if not sessions:
        parser.error("No map/session/data directories found")
    output = Path("result1and2")
    output.mkdir(exist_ok=True)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        batches = pool.map(process_session, sessions.values())
        for (town, name), rows in zip(sessions, tqdm.tqdm(batches, total=len(sessions))):
            results.setdefault(town, {})[name] = rows
            (output / f"{town}_{name}.json").write_text(json.dumps(rows, indent=2))
    Path("result.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
