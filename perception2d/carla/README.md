# CARLA camera data tools

Use a dedicated [CARLA](https://proceedings.mlr.press/v78/dosovitskiy17a.html) instance on localhost port 2000 with the optimized maps installed. Collection reloads the world, changes weather and spawns traffic and static objects. Use the matching CARLA Python API, NumPy, OpenCV and tqdm. Run from this directory.

```sh
mkdir -p captures/Town06
(cd auto_fetch_bbox && python collect_datas.py --map_name Town06 --output_dir ../captures/Town06)
(cd data_preprocess && python data_preprocess.py ../captures)
```

Each session creates rgb, seg and data folders under a timestamp. The static prop list is blueprint_static_cur.txt and bbox.json supplies prop dimensions. Preprocessing refines projected boxes using segmentation and writes result.json and per-session files in result1and2. Use a fresh output directory for each batch. These scripts provide the capture and filtering stages. The original simulator training images and dataset split are excluded.

The collector pairs RGB and segmentation frames by simulator frame ID and uses the same camera pose for both. Pixel boxes use half-open bounds. The preprocessing field `category` distinguishes vehicles (0) from props (1). Use `real_cat` for the CARLA blueprint ID. Keep adjacent frames from one drive together when splitting new data.

[CARLA citation](../../references.bib)
