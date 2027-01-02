# VOC training and COCO evaluation

We train [UnSniffer](https://github.com/Went-Liang/UnSniffer) on [PASCAL VOC](https://doi.org/10.1007/s11263-009-0275-4) and evaluate semantic screening on the COCO-Mix split of [MS COCO](https://doi.org/10.1007/978-3-319-10602-1_48). [BibTeX](../../references.bib)

## ODCT on COCO-Mix

Run `python odct.py` with NumPy. The file `matched.npz` stores image IDs, confidence scores, known/unknown targets and the original test flags (category 81). COCO-Mix splits by image and shares unknown categories across splits. CARLA also splits the unknown categories. We select the threshold that maximizes G, the sum of OOD recall and ID retention, on validation boxes. This gives 0.7192.

| Rule | OOD recall | ID retention | G | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Original UnSniffer | 71.43% | 69.18% | 1.4061 | 70.31% |
| ODCT | 82.31% | 67.51% | 1.4982 | 74.91% |

Among matched detections, ODCT flags 363 of 441 unknown objects and retains 644 of 954 known objects.

## Train and evaluate

Use a separate Python 3.9 environment on Linux with CUDA 11.3. Obtain the images and annotations following the [UnSniffer data instructions](https://github.com/Went-Liang/UnSniffer). Place the following files under this directory.

- VOC/JPEGImages, VOC/voc0712_train_all.json, VOC/voc0712_train_completely_annotation200.json and VOC/val_coco_format.json
- COCO/val2017 and COCO/annotations with instances_val2017_mixed_ID.json and instances_val2017_mixed_OOD.json

```sh
python -m pip install -r requirements-cu113.txt
bash detection/run_voc_training.sh
python evaluate.py
```

The default configuration uses four GPUs, a total batch size of 16 and 15,750 iterations. The launcher resumes an existing checkpoint under detection/data. The evaluation script calibrates detector thresholds on 200 VOC images, runs inference on COCO-Mix and matches boxes in descending IoU order at IoU ≥ 0.5. It writes a fresh matched.npz next to the trained model and prints the screening metrics. The archived example stays unchanged.
