# Preparing scene flow data

[SemanticFlow](../README.md) reads one HDF5 file per scene. This directory provides converters for [Argoverse 2 Sensor](#argoverse-2-sensor) and [Waymo](#waymo). The [nuScenes](https://www.nuscenes.org/nuscenes#download) converter is an empty placeholder in this release.

Use the separate [preprocessing environment](../envprocess.yaml) to keep the Waymo dependencies isolated from training. Run the commands from the SemanticFlow repository root. Replace the example paths with your own and use fresh output directories.

```bash
conda env create -f envprocess.yaml
conda activate dataprocess
```

## Argoverse 2 Sensor

If you already have the [AV2 Sensor dataset](https://www.argoverse.org/av2.html), set `AV2` to the parent of `sensor/`. Place the official `val-masks.zip` and, for test data, `test-masks.zip` in `$AV2/3d_scene_flow/`.

```bash
AV2=/absolute/path/to/av2
```

<details>
<summary>Download the raw logs and masks with s5cmd</summary>

The training and validation splits together exceed 1 TB before preprocessing. Download only the splits you need.

```bash
conda install -c conda-forge s5cmd
mkdir -p "$AV2/sensor/train" "$AV2/sensor/val" "$AV2/3d_scene_flow"
s5cmd --no-sign-request cp 's3://argoverse/datasets/av2/sensor/train/*' "$AV2/sensor/train/"
s5cmd --no-sign-request cp 's3://argoverse/datasets/av2/sensor/val/*' "$AV2/sensor/val/"
s5cmd --no-sign-request cp 's3://argoverse/tasks/3d_scene_flow/zips/*' "$AV2/3d_scene_flow/"
```

For the test split, substitute `test` for `val` in the directory and download commands. The separate [AV2 LiDAR collection](https://www.argoverse.org/av2.html#lidar-link) provides additional unlabeled scans and has different map and annotation coverage.

</details>

Convert the logs with [extract_av2.py](extract_av2.py). Adjust `--nproc` to suit your CPU and memory.

```bash
python dataprocess/extract_av2.py --av2_type sensor --data_mode train \
  --argo_dir "$AV2" --output_dir "$AV2/preprocess" --nproc 4

python dataprocess/extract_av2.py --av2_type sensor --data_mode val \
  --argo_dir "$AV2" --output_dir "$AV2/preprocess" --nproc 4 \
  --mask_dir "$AV2/3d_scene_flow"
```

The converter adds `sensor/<split>` to `--output_dir`. For validation and test, the matching mask archive supplies the evaluation timestamps. If the archive is missing, the converter skips `index_eval.pkl`. Check the output before starting a long job.

```bash
SENSOR="$AV2/preprocess/sensor"
ls "$SENSOR/train/index_total.pkl" "$SENSOR/val/index_total.pkl" "$SENSOR/val/index_eval.pkl"
```

## Waymo

Request access to the [Waymo Open Dataset](https://waymo.com/open/), install the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) and authenticate an account with access to the [scene flow bucket](https://console.cloud.google.com/storage/browser/waymo_open_dataset_scene_flow). The commands below use the preprocessed map archive from [Zenodo](https://zenodo.org/records/13744999).

```bash
WAYMO=/absolute/path/to/waymo
mkdir -p "$WAYMO/flowlabel"
gsutil -m cp -r gs://waymo_open_dataset_scene_flow/train "$WAYMO/flowlabel/"
gsutil -m cp -r gs://waymo_open_dataset_scene_flow/valid "$WAYMO/flowlabel/"
wget -O "$WAYMO/waymo_map.tar.gz" https://zenodo.org/records/13744999/files/waymo_map.tar.gz
tar -xzf "$WAYMO/waymo_map.tar.gz" -C "$WAYMO/flowlabel"
```

[extract_waymo.py](extract_waymo.py) reads `<flow_data_dir>/<mode>` and writes `<output_dir>/<mode>`. Use `--mode valid` for the downloaded validation folder.

```bash
python dataprocess/extract_waymo.py --mode train \
  --flow_data_dir "$WAYMO/flowlabel" --map_dir "$WAYMO/flowlabel/map" \
  --output_dir "$WAYMO/preprocess" --nproc 4
```

## Inspect the output

Each `<scene_id>.h5` groups frames by timestamp. The [index builder](misc_data.py) writes scene and timestamp pairs to `index_total.pkl`. The [data loader](../src/dataset.py) uses those pairs to select consecutive scans.

| Fields | Contents |
| --- | --- |
| `lidar`, `ground_mask`, `pose` | Points, ground flags and sensor pose |
| `flow`, `flow_is_valid`, `flow_category_indices`, `ego_motion` | Ground truth where available |
| `eval_mask` | Points selected by the AV2 evaluation mask |
| `dufo_label`, `label` | Motion and cluster pseudo-labels added by [process.py](../process.py) |

To inspect ground-truth flow on a machine with a display, switch back to the training environment and open a split with flow labels.

```bash
conda activate seflow
python tools/visualization.py --data_dir "$SENSOR/val" --res_name flow
```

<details>
<summary>Scene and frame counts from the original preprocessing notes</summary>

| Collection | Split | Scenes | Frames |
| --- | --- | ---: | ---: |
| AV2 Sensor | train | 750 | 110,071 |
| AV2 Sensor | val | 150 | 23,547 |
| AV2 Sensor | test | 150 | 23,574 |
| AV2 LiDAR | train | 16,000 | — |
| AV2 LiDAR | val | 2,000 | 597,590 |
| AV2 LiDAR | test | 2,000 | 597,575 |
| Waymo | train | 799 | 155,687 |
| Waymo | valid | 203 | 39,381 |

</details>

The AV2 converter follows [DeFlow](https://github.com/KTH-RPL/DeFlow). The Waymo pipeline builds on [SeFlow](https://github.com/KTH-RPL/SeFlow) and the map-based ground removal in [ZeroFlow](https://github.com/kylevedder/zeroflow).

[Continue to pseudo-label generation and training](../README.md#prepare-the-scans)
