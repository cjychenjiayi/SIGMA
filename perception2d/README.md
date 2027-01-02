# 2D perception and semantic uncertainty

We adapt [UnSniffer](https://github.com/Went-Liang/UnSniffer) for CARLA and use object detection confidence thresholding (ODCT) to identify uncertain detections in [SIGMA](https://arxiv.org/abs/2610.09520).

## CARLA inference

Download [SIGMA-weights.zip](https://github.com/cjychenjiayi/SIGMA/releases/download/v1.0.0/SIGMA-weights.zip) and extract it in the repository root. The two model-only files belong in `perception2d/weights/`. The script verifies their SHA-256 digests against [models.json](models.json). Run the following commands from this directory on an NVIDIA GPU.

```sh
python infer.py --variant edge --output outputs/edge examples/*
python infer.py --variant cloud --output outputs/cloud examples/*
```

Tested with Python 3.8, PyTorch 2.3.0 (CUDA 12.1), torchvision 0.18.0 and Detectron2 0.6 built against this PyTorch installation. Install the remaining dependencies from `requirements-inference.txt` and the system ImageMagick libraries for Wand. The [benchmark](benchmark/) uses a separate environment.

## Edge and cloud models

The archive includes an edge detector and an extended cloud detector with broader category coverage.

The edge model has 39 foreground labels, including 38 known categories and a shared `unknown_carla` label. Compare the planter in Town04-1 in the [edge](predictions/edge/Town04-1.jpg) and [cloud](predictions/cloud/Town04-1.jpg) outputs.

The [model registry](models.json) lists the labels in checkpoint order. See the [CARLA scripts](carla/) to collect and preprocess images.

![Town06 edge output](predictions/edge/Town06.jpg)

Each run saves overlays and `detections.json`. ODCT flags a detection when the highest softmax probability among the 38 known categories (`known_msp`) falls below 0.8.

The [cloud overlays](predictions/cloud/) display named detections with scores of at least 0.5. The JSON file records each candidate’s score and display flag.

## References and license

For detector training and ODCT evaluation, see the [VOC and COCO-Mix instructions](benchmark/). If you use this module, please cite [SIGMA](https://arxiv.org/abs/2610.09520) and the original detector paper.

Wenteng Liang, Feng Xue, Yihao Liu, Guofeng Zhong, and Anlong Ming. [Unknown Sniffer for Object Detection: Don't Turn a Blind Eye to Unknown Objects](https://openaccess.thecvf.com/content/CVPR2023/papers/Liang_Unknown_Sniffer_for_Object_Detection_Dont_Turn_a_Blind_Eye_CVPR_2023_paper.pdf). CVPR, 2023. [BibTeX](../references.bib)

[UnSniffer](https://github.com/Went-Liang/UnSniffer/blob/main/LICENSE) uses the [Apache License, Version 2.0](LICENSE).
