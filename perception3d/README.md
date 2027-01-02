# 3D bounding box uncertainty

We developed this module for [SIGMA](https://arxiv.org/abs/2610.09520) and previously released it in our [standalone 3D repository](https://github.com/cjychenjiayi/3D_Bbox_uncertainty).

Our implementation builds on [GLENet](https://github.com/Eaphan/GLENet) and [OpenPCDet](https://github.com/open-mmlab/OpenPCDet). GLENet estimates uncertainty in ground-truth annotations. We extend its [Voxel R-CNN](https://arxiv.org/abs/2012.15712) detector with a Gaussian regression head that estimates uncertainty for each predicted box at inference time.

![KITTI camera and bird’s-eye views of predicted boxes and positional uncertainty](assets/readme/qualitative_uncertainty_frame_000008.png)

## KITTI analysis

[Download the epoch 80 validation predictions](analysis/kitti_val_epoch80.npz) for all 3,769 frames, including frames with no detections. The [analysis guide](analysis/#validation-predictions) describes the arrays and how to match them to your own KITTI annotations.

Run the [calibration analysis](analysis/) on CPU with the included statistics. From the SIGMA root, run the following commands.

```sh
python -m pip install numpy scipy scikit-learn
python perception3d/analysis/analyze.py
```

The analysis groups detections by predicted uncertainty, measures full-box coverage and fits a distance-dependent margin for CARLA.

![Mean BEV overlap loss by uncertainty group](assets/readme/uncertainty_tracks_error.png)

## Detector setup

Run the command blocks from `SIGMA/perception3d/`. Choose the [inference environment](envs/inference.yml) for evaluation and visualization or the [training environment](envs/train.yml) for optimization. The training recipe includes TensorBoard. Both target Linux x86-64 with Python 3.8, PyTorch 1.10.2 and CUDA 11.3.

Install a CUDA 11.3 toolkit with development headers, a compatible C/C++ compiler and the system development headers including `crypt.h`. Set `CUDA_HOME` to the toolkit directory and put its `bin` on `PATH`. The distributed training launcher also uses `nc` to check ports.

```sh
# Set task=train for training.
task=inference
conda env create -f "envs/$task.yml"
conda activate "sigma-3d-$task"
# Compile SharedArray against the NumPy headers in this environment.
python -m pip install --no-build-isolation SharedArray==3.2.4
python setup.py build_ext --inplace
```

We checked the released weights on eight KITTI validation frames and verified one training batch through backpropagation with the public configuration. The training recipe describes this check. The original two-GPU run used a total batch size of four for 80 epochs.

Download the [KITTI object detection data](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d). The object directory should contain `training/` and `testing/` with calibration, left camera images and Velodyne scans, plus `training/label_2/`. Training also requires [road planes](https://drive.google.com/file/d/1d5mq0RXRnvHPVeKx6Q612z0YRO1t2wAp/view?usp=sharing) under `training/planes/`. Extract the archive so that `training/planes/000000.txt` exists before training.

```sh
bash tools/scripts/setup_kitti_symlinks.sh /path/to/KITTI/object
python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos \
  tools/cfgs/dataset_configs/kitti_dataset.yaml
```

## Inference and visualization

Our [epoch 80 checkpoint](https://github.com/cjychenjiayi/3D_Bbox_uncertainty/releases/tag/bbox_uncertain_checkpoint) is hosted in the standalone repository. Use one GPU to export the validation predictions.

```sh
mkdir -p checkpoints/gaussian
wget -O checkpoints/gaussian/checkpoint_epoch_80.pth \
  https://github.com/cjychenjiayi/3D_Bbox_uncertainty/releases/download/bbox_uncertain_checkpoint/checkpoint_epoch_80.pth
echo "bdb2d2335e278dc7a4ee4c0abd2fe2ad596d36c3e430f8efcb45645c7c846a63  checkpoints/gaussian/checkpoint_epoch_80.pth" | sha256sum -c -
cd tools
python test_gaussian.py --cfg_file cfgs/kitti_models/GLENet_VR_gaussian.yaml \
  --batch_size 4 --ckpt ../checkpoints/gaussian/checkpoint_epoch_80.pth --save_to_file
```

The [exporter](tools/eval_utils/eval_utils_gaussian.py) saves box coordinates, labels, detection scores and `uncertainty_xyz`. See [localization plots](uncertain_influence/) for the export path and [calibration](analysis/) to regenerate the scalar statistics.

```sh
cd tools
python vis_pic_uncertain.py --cfg_file cfgs/kitti_models/GLENet_VR_gaussian.yaml \
  --ckpt ../checkpoints/gaussian/checkpoint_epoch_80.pth \
  --uncertainty_scale 1.0 --save_dir ../visualization_outputs/vis_full_uncertainty
```

## Training

The [Gaussian head](pcdet/models/roi_heads/voxelrcnn_gaussian_iou_head.py) predicts a log variance for each of seven encoded box parameters, including yaw. For a foreground proposal $q$, let $\delta_{q,d}$ be the prediction error in encoded coordinates and $s_{q,d}$ the predicted log variance clipped to $[-5,5]$. The [KITTI configuration](tools/cfgs/kitti_models/GLENet_VR_gaussian.yaml) uses the following regression loss.

$$
\mathcal{L}_{\mathrm{reg},q} =
\sum_{d=1}^{7}\left[e^{-s_{q,d}}\operatorname{SmoothL1}(\delta_{q,d}) + \tfrac{1}{2}s_{q,d}\right] + \mathcal{L}_{\mathrm{corner},q}.
$$

[Smooth L1](pcdet/utils/loss_utils.py) switches from quadratic to linear at an absolute error of $1/9$. The corner term compares the decoded box with the ground truth. Training averages this loss over foreground proposals.

```sh
cd tools
bash scripts/dist_train.sh 2 --cfg_file cfgs/kitti_models/GLENet_VR_gaussian.yaml \
  --batch_size 4 --epochs 80 --extra_tag full_gaussian_run
```

For GLENet's original label uncertainty workflow, see the [CVAE instructions](cvae_uncertainty/).

## References and licenses

Please cite [SIGMA](https://arxiv.org/abs/2610.09520) and the original work relevant to your use. [BibTeX](../references.bib)

- Zhang et al., [GLENet: Boosting 3D Object Detectors with Generative Label Uncertainty Estimation](https://doi.org/10.1007/s11263-023-01869-9), IJCV, 2023.
- Deng et al., [Voxel R-CNN: Towards High Performance Voxel-based 3D Object Detection](https://arxiv.org/abs/2012.15712), AAAI, 2021.
- OpenPCDet Development Team, [OpenPCDet](https://github.com/open-mmlab/OpenPCDet), 2020.
- Geiger et al., [Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite](https://doi.org/10.1109/CVPR.2012.6248074), CVPR, 2012.

[GLENet](https://github.com/Eaphan/GLENet/blob/main/LICENSE) and [OpenPCDet](https://github.com/open-mmlab/OpenPCDet/blob/master/LICENSE) use the [Apache License, Version 2.0](LICENSE). The bundled [KITTI evaluator](https://github.com/traveller59/kitti-object-eval-python) retains its [MIT License](pcdet/datasets/kitti/kitti_object_eval_python/LICENSE).
