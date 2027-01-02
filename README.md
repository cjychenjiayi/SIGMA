# SIGMA

**[Not All Uncertainty Matters: Simulation-in-the-Loop Fast-Slow Reasoning for Decision-Critical Autonomous Driving System](https://arxiv.org/abs/2610.09520)**

Jiayi Chen, Shuai Wang, Guangxu Zhu, Derrick Wing Kwan Ng, Chengzhong Xu, and Kaibin Huang

[Project page](https://cjychenjiayi.github.io/SIGMA/) · [Paper](https://arxiv.org/abs/2610.09520) · [▶ SIGMA video](#sigma-video) · [2D checkpoints](https://github.com/cjychenjiayi/SIGMA/releases/download/v1.0.0/SIGMA-weights.zip) · [3D checkpoint](https://github.com/cjychenjiayi/3D_Bbox_uncertainty/releases/download/bbox_uncertain_checkpoint/checkpoint_epoch_80.pth) · [BibTeX](references.bib)

An unfamiliar object beside the road may have little effect on the vehicle's path. A small error in the position of a barrier can force a detour. SIGMA simulates how the plan changes under plausible perception errors and uses the expected reduction in planning cost to prioritize requests for cloud assistance.

![SIGMA system overview](planning/media/SIGMA-overview.png)

## SIGMA video

[![OCP and SIGMA on four routes](planning/media/Overview.jpg)](https://cjychenjiayi.github.io/SIGMA/)

**[Watch the comparison](https://cjychenjiayi.github.io/SIGMA/)** · [Overview MP4](planning/media/SIGMA-Overview.mp4) · [Full comparison at 1×](planning/media/SIGMA.mp4)

The video shows two cloud slots and a 4 s evaluation window. Both policies serve Town03. OCP selects Town04-1 next, while SIGMA serves Town06 to avoid a detour.

| Fast and slow reasoning at 1× | Video |
| --- | --- |
| Static obstacles on a highway | [Town06](planning/media/Town06.mp4) |
| Turning with a moving Cybertruck | [Town03](planning/media/Town03.mp4) |
| Two slots for four vehicles | [Four vehicles](planning/media/SIGMA-Fast-Slow.mp4) |

[Generate all videos](carla_env/#generate-the-project-videos) · [English rendering script](carla_env/videos.sh)

## Code and demos

- **[Four-vehicle experiment](carla_env/fleet/)** — Reproduce Tables VII and VIII for one and two cloud slots with 3, 4 and 5 s evaluation windows using fixed observations and 70 recorded CARLA drives. Run `bash carla_env/fleet/run.sh all` after installing the [dependencies](carla_env/fleet/README.md).

- **[2D perception](perception2d/)** — We extend [UnSniffer](https://github.com/Went-Liang/UnSniffer) with semantic uncertainty screening. Run the edge and cloud detectors on CARLA images or train on PASCAL VOC and evaluate on COCO-Mix.
- **[3D perception](perception3d/)** — We build on [GLENet](https://github.com/Eaphan/GLENet) to estimate uncertainty in predicted 3D boxes. We previously released this module in our [standalone 3D repository](https://github.com/cjychenjiayi/3D_Bbox_uncertainty). We provide [KITTI validation predictions and calibration experiments](perception3d/analysis/) and [detector environments](perception3d/#detector-setup).
- **[Planning](planning/)** — Watch the four-vehicle comparison in CARLA or run the [Town06 forward simulation demo](planning/forward_sim/).
- **[CARLA environment](carla_env/)** — Run Town03 and Town06 in closed loop with ROS Bridge, RDA and online perception. The same command records and renders both drives.

## Citation

If you use SIGMA, please cite our paper.

```bibtex
@article{chen2026sigma,
  title   = {Not All Uncertainty Matters: Simulation-in-the-Loop Fast-Slow Reasoning for Decision-Critical Autonomous Driving System},
  author  = {Chen, Jiayi and Wang, Shuai and Zhu, Guangxu and Ng, Derrick Wing Kwan and Xu, Chengzhong and Huang, Kaibin},
  journal = {arXiv preprint arXiv:2610.09520},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.09520}
}
```

Please also cite the [original works](references.bib) relevant to the components you use.

## OCP · IROS 2025

**[Opportunistic Collaborative Planning with Large Vision Model Guided Control and Joint Query-Service Optimization](https://doi.org/10.1109/IROS60139.2025.11245999)**

[IROS video](https://cjychenjiayi.github.io/files/videos/iros-ocp-full.mp4) · [DOI 10.1109/IROS60139.2025.11245999](https://doi.org/10.1109/IROS60139.2025.11245999)

![OCP system overview](https://arxiv.org/html/2504.18057v1/fig1.png)

### OCP citation

```bibtex
@inproceedings{chen2025joint,
  title     = {Opportunistic Collaborative Planning with Large Vision Model Guided Control and Joint Query-Service Optimization},
  author    = {Chen, Jiayi and Wang, Shuai and Li, Guoliang and Xu, Wei and Zhu, Guangxu and Ng, Derrick Wing Kwan and Xu, Chengzhong},
  booktitle = {2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2025},
  pages     = {951--958},
  doi       = {10.1109/IROS60139.2025.11245999}
}
```
