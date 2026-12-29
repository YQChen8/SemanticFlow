# Visualization and checkpoint tools

Run these commands from the repository root with the `seflow` environment active. Set `SENSOR` and `WORK` as in the [training and export guide](../README.md#export-predictions).

## Inspect scans and predictions

Open a display to view ground-truth flow or the saved predictions. Press Space to start or pause, N to step through frames, P to save a screenshot and viewpoint, or Q to exit.

```bash
python tools/visualization.py --data_dir "$SENSOR/val" --res_name flow
python tools/visualization.py --data_dir "$WORK/val" --res_name flow_est
python tools/visualization.py --data_dir "$WORK/val" --res_name est_label0
```

For headless export, the following command writes colored and gray point clouds plus arrows for moving points. Use `--save_arrows=False` to write only the point clouds. File numbers refer to entries in `index_total.pkl`. The last scan of each scene has no successor, so its index is skipped.

```bash
python tools/visualization_save.py --data_dir "$WORK/val" --res_name flow_est \
  --start_id 0 --output_dir "$WORK/flow_ply"
```

[duibi.py](duibi.py) renders PLY files in argument order using one camera. It requires OpenCV and an Open3D rendering context. Pass `--viewpoint` to reuse an existing camera file.

```bash
python tools/duibi.py "$WORK/ply/pc0_gray_0.ply" "$WORK/ply/pc0_0.ply" \
  --output-dir "$WORK/frames" --video "$WORK/comparison.mp4"
```

## SUSCape instance export

[eval_suscape.py](../eval_suscape.py) pairs sorted PCD and JSON files from a single scene. Supply equally sized directories in matching time order. Each pose file must have a `lidarPose` array of 16 values. The script samples half the points per scan and exports one colored PLY per scan pair. It does not compute AV2 evaluation metrics.

```bash
python eval_suscape.py checkpoint="$CHECKPOINT" pcd_dir="$PCD_DIR" \
  pose_dir="$POSE_DIR" output_dir=output_suscape
```

## Convert older checkpoints

Use only trusted checkpoints and write to a new file. [zerof2ours.py](zerof2ours.py) places compatible [ZeroFlow weights](https://github.com/kylevedder/zeroflow_weights/tree/master/argo) into a [FastFlow3D checkpoint](https://zenodo.org/records/12632962). [write4conf.py](write4conf.py) updates the Python target path in older SeFlow checkpoints. These conversions preserve the original model architecture. Joint instance export requires a checkpoint trained with the SemanticFlow mask head.

```bash
python tools/zerof2ours.py --model_path "$ZEROFLOW" --reference_path "$FASTFLOW3D" \
  --output_path converted_zeroflow.ckpt
python tools/write4conf.py --model_path "$OLD_CHECKPOINT" --output_path converted_seflow.ckpt
```
