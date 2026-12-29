#!/usr/bin/env python3
"""Use an archived CARLA UnSniffer predictor on saved camera frames."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REGISTRY = Path(__file__).resolve().with_name('models.json')


def read_sample(path):
    with Image.open(path) as image:
        bgr = np.ascontiguousarray(np.asarray(image.convert('RGB'))[:,:,::-1])
    return bgr, {'sample_label': path.stem, 'source_kind': 'rgb_image'}


def main():
    registry = json.loads(REGISTRY.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    aliases = {'edge': 'carla39', 'cloud': 'cloud51'}
    parser.add_argument('--variant', choices=[*aliases, *registry['models']],
                        metavar='{edge,cloud}', default='edge')
    parser.add_argument('--asset-root', type=Path, default=REGISTRY.parent)
    parser.add_argument('--threshold', type=float, default=0.8, help='Local ODCT screening threshold')
    args = parser.parse_args()
    args.variant = aliases.get(args.variant, args.variant)
    if not 0 <= args.threshold <= 1:
        parser.error('threshold must be in [0,1]')
    samples = [path.resolve(strict=True) for path in args.samples]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    spec = registry['models'][args.variant]
    assets = args.asset_root.resolve(strict=True)
    source = assets / 'detector'
    title = spec['title']
    named_only = spec['named_only']
    weights = assets / spec['weights']
    config = source / spec['config']
    inference_config = source / 'configs/Inference/standard_nms.yaml'
    sys.path.insert(0, str(source))

    import torch
    from core.setup import add_probabilistic_config
    from detectron2.config import get_cfg
    from detectron2.data import transforms as T
    from inference.inference_utils import build_predictor

    torch.set_num_threads(2)
    cfg = get_cfg()
    add_probabilistic_config(cfg)
    # The legacy trainer registered this field before saving flattened configs.
    cfg.MODEL.ROI_BOX_HEAD.DROPOUT_RATE = cfg.MODEL.PROBABILISTIC_MODELING.DROPOUT_RATE
    cfg.merge_from_file(str(config))
    cfg.merge_from_file(str(inference_config))
    classes = spec['classes']
    if cfg.MODEL.ROI_HEADS.NUM_CLASSES != len(classes):
        raise ValueError('Registered class names do not match the original model configuration')
    digest = hashlib.sha256()
    with weights.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != spec['sha256']:
        raise ValueError(f'Unexpected checkpoint for {args.variant}: {weights}')
    cfg.MODEL.WEIGHTS = str(weights)
    cfg.MODEL.DEVICE = 'cuda'
    # Prevent the legacy predictor's resume=True from overriding the selected weight.
    cfg.OUTPUT_DIR = str(output / 'loader')
    if (Path(cfg.OUTPUT_DIR) / 'last_checkpoint').exists():
        raise RuntimeError('Unexpected last_checkpoint in private inference output')
    start = time.monotonic()
    model = build_predictor(cfg)
    load_seconds = time.monotonic() - start
    resize = T.ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST] * 2, cfg.INPUT.MAX_SIZE_TEST)
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    if not Path(font_path).exists(): font_path='DejaVuSans.ttf'
    known_count = classes.index('unknown_carla') if 'unknown_carla' in classes else len(classes)
    label_font = ImageFont.truetype(font_path, 15)
    title_font = ImageFont.truetype(font_path, 19)
    def predict(sample, warm_up=False):
        bgr, meta = read_sample(sample)
        image = bgr[:, :, ::-1] if cfg.INPUT.FORMAT == 'RGB' else bgr
        height, width = image.shape[:2]
        def infer():
            torch.cuda.synchronize()
            started = time.monotonic()
            resized = resize.get_transform(image).apply_image(image)
            tensor = torch.as_tensor(np.ascontiguousarray(resized.transpose(2, 0, 1)), dtype=torch.float32)
            with torch.no_grad():
                predicted = model([{'image': tensor, 'height': height, 'width': width}]).to('cpu')
            torch.cuda.synchronize()
            return predicted, (time.monotonic() - started) * 1000

        warmup_ms = infer()[1] if warm_up else None
        predicted, elapsed = infer()
        overlay = Image.fromarray(bgr[:, :, ::-1])
        draw = ImageDraw.Draw(overlay)
        rows = []
        for box, value, score, goc, logits, energy in zip(
                predicted.pred_boxes.tensor.tolist(), predicted.pred_classes.tolist(),
                predicted.scores.tolist(), predicted.complete_scores.tolist(), predicted.inter_feat,
                torch.logsumexp(predicted.inter_feat[:, :cfg.MODEL.ROI_HEADS.NUM_CLASSES], dim=1).tolist()):
            probs = logits.softmax(0)
            assert len(probs)==len(classes)+1
            name = 'Unknown (OOD)' if value == 81 else classes[value]
            unknown = value == 81 or name == 'unknown_carla'
            returned = not (named_only and unknown)
            displayed = returned and (goc >= .5 if value == 81 else score >= .5)
            msp = float(probs[:known_count].max())
            rows.append({'known_msp':msp, 'odct': msp < args.threshold if args.variant == 'carla39' else None, 'xyxy': box, 'class_id': value, 'class_name': name, 'score': score,
                         'objectness_goc': goc, 'energy': energy,'softmax':probs.tolist(), 'returned': returned, 'displayed': displayed})
            if displayed:
                color = '#ffb43b' if unknown else '#48ee89'
                draw.rectangle(box, outline=color, width=3)
                x, y = int(box[0]), max(62, int(box[1]) - 20)
                label = f'{name} {goc if value == 81 else score:.2f}'
                draw.rectangle((x, y, x + label_font.getlength(label) + 8, y + 20), fill='#122017')
                draw.text((x + 4, y), label, fill=color, font=label_font)
        filename = sample.stem + '.jpg'
        report = {'frame': filename, 'sensor': meta, 'pixel_sha256': hashlib.sha256(bgr.tobytes()).hexdigest(),
                  'inference_ms': elapsed, 'warmup_ms': warmup_ms, 'detections': rows}
        draw.rectangle((0, 0, width, 60), fill='#152331')
        draw.text((12, 6), meta["sample_label"], fill='white', font=title_font)
        mode = 'named only' if named_only else 'green: class, amber: OOD'
        font = ImageFont.truetype(font_path, min(15, max(10, width//40)))
        draw.text((12, 33), f'{title} (2024) | {elapsed:.0f} ms | {mode}', fill='#dce9f3', font=font)
        overlay.save(output / filename, quality=94)
        print(f'{filename}: {len(rows)} boxes, {sum(row["displayed"] for row in rows)} shown, {elapsed:.1f} ms', flush=True)
        return report

    details = [predict(sample,warm_up=index==0) for index,sample in enumerate(samples)]

    report = {'variant': args.variant, 'weights':weights.name, 'checkpoint_sha256': digest.hexdigest(),
              'config': str(config), 'inference_config': str(inference_config), 'class_names': classes,
              'device': torch.cuda.get_device_name(), 'load_seconds': load_seconds,
              'energy_threshold': model.energy_threshold_ID,
              'ncut_threshold': model.ncut_threshold, 'display_min_confidence': .5, 'named_only': named_only,
              'frames': details}
    (output / 'detections.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
