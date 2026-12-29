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

The [checkpoint archive](https://github.com/cjychenjiayi/SIGMA/releases/download/v1.0.0/SIGMA-weights.zip) includes the edge model and an extended cloud model with broader category coverage.

The edge checkpoint has 39 foreground labels, covering 38 known categories and one shared `unknown_carla` label. ODCT uses the highest confidence among the 38 known categories. A familiar category can still trigger ODCT when confidence is low. For example, compare the planter in Town04-1 in the [edge output](predictions/edge/Town04-1.jpg) and the [cloud output](predictions/cloud/Town04-1.jpg).

The [model registry](models.json) lists the labels in checkpoint order. The [collection and preprocessing scripts](carla/) are included separately from the CARLA training images.

![Town06 edge output](predictions/edge/Town06.jpg)

Each run writes overlays and `detections.json`. The edge model computes `known_msp` after applying softmax over all logits. ODCT flags values below 0.8 by default. The objectness score `objectness_goc` and the display filter are separate. The COCO threshold is fitted independently.

The [cloud overlays](predictions/cloud/) show only named detections with a score of at least 0.5. In Town03, all named detections fall below this threshold. In Town04-2, all candidates are unknown. The JSON retains both the scores and the display flags.

## References and license

For detector training and ODCT evaluation, see the [VOC and COCO-Mix instructions](benchmark/). If you use this module, please cite [SIGMA](https://arxiv.org/abs/2610.09520) and the original detector paper.

Wenteng Liang, Feng Xue, Yihao Liu, Guofeng Zhong, and Anlong Ming. [Unknown Sniffer for Object Detection: Don't Turn a Blind Eye to Unknown Objects](https://openaccess.thecvf.com/content/CVPR2023/papers/Liang_Unknown_Sniffer_for_Object_Detection_Dont_Turn_a_Blind_Eye_CVPR_2023_paper.pdf). CVPR, 2023. [BibTeX](../references.bib)

[UnSniffer](https://github.com/Went-Liang/UnSniffer/blob/main/LICENSE) uses the [Apache License, Version 2.0](LICENSE).
