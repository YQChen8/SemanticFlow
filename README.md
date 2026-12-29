# SemanticFlow

**IROS 2026** &nbsp; · &nbsp; [Paper](https://arxiv.org/abs/2503.14837) &nbsp; · &nbsp; [Data preparation](dataprocess/README.md) &nbsp; · &nbsp; [Model](src/models/deflow.py) &nbsp; · &nbsp; [Training configuration](conf/config.yaml)

Given two LiDAR scans, SemanticFlow estimates where each point moves and which points belong to the same object. It learns scene flow and instance segmentation together from unlabeled scans.

## Set up the environment

The [environment file](environment.yaml) specifies Python 3.8, PyTorch 2.0.0 and CUDA 11.7. Use an NVIDIA GPU and a matching CUDA toolkit with `nvcc`. Run the examples from the repository root.

```bash
git clone --recursive https://github.com/YQChen8/SemanticFlow.git
cd SemanticFlow
mamba env create -f environment.yaml
mamba activate seflow
python -m pip install matplotlib
nvcc --version
(cd assets/cuda/mmcv && python setup.py install)
(cd assets/cuda/chamfer3D && python setup.py install)
(cd pointnet2 && python setup.py install)
```

## Prepare the scans

Use the [dataset guide](dataprocess/README.md) to convert Argoverse 2 Sensor logs to HDF5. To inspect the format first, see `demo_data.zip` in the [SeFlow sample data](https://zenodo.org/records/12751363).

Set `SENSOR` to the absolute path of the processed directory containing `train/` and `val/`. Each split needs its own `index_total.pkl` and scene files. The default validation protocol also reads `val/index_eval.pkl`.

```bash
SENSOR=/absolute/path/to/av2/preprocess/sensor
```

The self-supervised loss reads the `label` field from the training scans. If your files lack pseudo-labels, [process.py](process.py) runs DUFOMap and then clusters the dynamic points. **It writes to the training files in place.** Use a writable working copy. The default range covers the first scene only. This command processes all scenes.

```bash
python process.py --data_dir "$SENSOR/train" --scene_range '[-1,-1]'
```

## Train

The example uses the DeFlow backbone with two refinement iterations. It keeps W&B logs offline. [train.py](train.py) prints the checkpoint directory at startup.

```bash
python train.py model=deflow model.target.num_iters=2 \
  train_data="$SENSOR/train" val_data="$SENSOR/val" \
  lr=2e-4 epochs=1000 batch_size=2 wandb_mode=offline \
  model.val_monitor=val/Dynamic/Mean loss_fn=seflowLoss \
  'add_seloss={chamfer_dis:1.0,static_flow_loss:1.0,dynamic_chamfer_dis:1.0,cluster_based_pc0pc1:1.0,rigid_loss:1.0,smooth_loss:0.5,mask_loss:0.0,bf_mask_loss:0.1,fg_consistent:5.0}'
```

## Evaluate a checkpoint

[eval.py](eval.py) appends `av2_mode` to `dataset_path`. Give it the **parent** of the validation split and the path to a trained Lightning checkpoint.

```bash
CHECKPOINT=/absolute/path/to/model.ckpt
python eval.py checkpoint="$CHECKPOINT" dataset_path="$SENSOR" av2_mode=val
```

## Export predictions

> [!WARNING]
> [save.py](save.py) opens the HDF5 files in **read/write mode**. The [prediction writer](src/trainer.py) writes a flow field and `est_label0` into each frame. Use a fresh copy for each run, with enough free space for the split and the exported point clouds. Keep the original `flow` field for ground truth.

Here `dataset_path` points directly to the **copied split**. The example stores motion as `flow_est` and exports instance colors to PLY with [visualization_save.py](tools/visualization_save.py).

```bash
WORK=$(mktemp -d "$PWD/predictions.XXXXXXXX") &&
  cp -RL "$SENSOR/val" "$WORK/val" &&
  python save.py checkpoint="$CHECKPOINT" dataset_path="$WORK/val" res_name=flow_est &&
  python tools/visualization_save.py --data_dir "$WORK/val" \
    --res_name est_label0 --start_id 0 --output_dir "$WORK/ply"
```

## Acknowledgements

SemanticFlow builds on [SeFlow](https://github.com/KTH-RPL/SeFlow) and [DeFlow](https://github.com/KTH-RPL/DeFlow). We thank their authors for sharing the models, data pipeline and evaluation tools.
