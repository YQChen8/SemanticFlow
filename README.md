# SemanticFlow

**A Self-Supervised Framework for Joint Scene Flow Prediction and Instance Segmentation in Dynamic Environments**

[IEEE/RSJ IROS 2026 · pp. 10384–10391](https://doi.org/10.1109/IROS61738.2026.11776641) · [Free PDF](https://arxiv.org/pdf/2503.14837) · [DBLP](https://dblp.org/rec/conf/iros/ChenZH26) · [AV2 v2 weights](https://github.com/YQChen8/SemanticFlow/releases/tag/av2-v2-e17) · [Data preparation](dataprocess/README.md) · [Training](#train)

Which points in two LiDAR scans belong to the same moving car? SemanticFlow learns a joint answer from unlabeled scans. A coarse split between foreground and background gives the model a starting point. As it refines point motion, it also updates the instance masks.

**Before reusing code**, check the [BSD 3-Clause license](LICENSE) and [third-party notices](THIRD_PARTY.md). Some components have separate terms or unresolved permissions, including parts of the training loss and Argoverse preprocessing.

[![A pair of scans goes through coarse segmentation, shared feature extraction and a two-head decoder](assets/docs/semanticflow.png)](https://arxiv.org/html/2503.14837v1)

*Figure 2 of the [preprint](https://arxiv.org/html/2503.14837v1). The two prediction heads share a recurrent decoder. Object masks constrain the motion of points on the same object, and motion helps refine the masks.*

## Try the AV2 v2 weights

[**Download epoch 17 · 26.37 MiB**](https://github.com/YQChen8/SemanticFlow/releases/download/av2-v2-e17/semanticflow-av2-v2-e17.safetensors) · [Input format and verification](MODEL_CARD.md) · [SHA-256](https://github.com/YQChen8/SemanticFlow/releases/download/av2-v2-e17/SHA256SUMS)

Run one synthetic pair on CPU with a standard PyTorch installation. This path uses three Python packages and needs no training checkpoint, dataset or compiled project extensions. The example was checked on Linux with Python 3.8 and PyTorch 2.0.

```bash
git clone https://github.com/YQChen8/SemanticFlow.git
cd SemanticFlow
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-inference.txt
curl -fLO https://github.com/YQChen8/SemanticFlow/releases/download/av2-v2-e17/semanticflow-av2-v2-e17.safetensors
python infer.py --example --output prediction.npz
```

[`infer.py`](infer.py) verifies the download, then returns full displacement, AV2 v2 residual displacement and a per-pair instance slot for each of the 512 example points. To process your own scans, replace `--example` with `--input pair.npz` and give a fresh output name. The [model card](MODEL_CARD.md) documents all six input arrays and the comparison with a retained AV2 v2 export across 150 scenes.

## From the paper to this implementation

| Stage | Entry point |
| --- | --- |
| Extract dynamic candidates and cluster points | [Preprocessing](process.py) |
| Encode consecutive scans and refine flow and instance masks | [Model](src/models/deflow.py) · [Decoder](src/models/basic/decoder.py) |
| Couple the two tasks during training | [Loss functions](src/lossfuncs.py) · [Configuration](conf/config.yaml) |
| Return estimates to the original point order | [Prediction writer](src/predictions.py) |

## Set up the environment

For training, GPU inference or the full evaluation pipeline, use the following setup. The [environment file](environment.yaml) specifies Python 3.8, PyTorch 2.0.0 and CUDA 11.7. Use an NVIDIA GPU and a matching CUDA toolkit with `nvcc`. Run the examples from the repository root.

```bash
git clone --recursive https://github.com/YQChen8/SemanticFlow.git
cd SemanticFlow
mamba env create -f environment.yaml
mamba activate seflow
nvcc --version
(cd assets/cuda/mmcv && python setup.py install)
(cd assets/cuda/chamfer3D && python setup.py install)
(cd pointnet2 && python setup.py install)
```

After building the extensions, run `python -m unittest discover -s tests -v`. These CPU checks use synthetic data and random model weights. See the [setup notes](assets/README.md) for Docker and Slurm examples.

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

The example uses the DeFlow backbone with two refinement iterations. W&B defaults to offline logging. Set `wandb_mode=disabled` for local CSV logs or `wandb_mode=online` to use your own W&B account. [train.py](train.py) prints the checkpoint directory at startup.

```bash
python train.py model=deflow model.target.num_iters=2 \
  train_data="$SENSOR/train" val_data="$SENSOR/val" \
  lr=2e-4 epochs=1000 batch_size=2 wandb_mode=offline \
  model.val_monitor=val/Dynamic/Mean loss_fn=seflowLoss \
  'add_seloss={chamfer_dis:1.0,static_flow_loss:1.0,dynamic_chamfer_dis:1.0,cluster_based_pc0pc1:1.0,rigid_loss:1.0,smooth_loss:0.5,mask_loss:0.0,bf_mask_loss:0.1,fg_consistent:5.0}'
```

## Evaluate a checkpoint

[eval.py](eval.py) appends `av2_mode` to `dataset_path`. Give it the **parent** of the validation split and the path to the released weights or a trusted Lightning training checkpoint.

```bash
CHECKPOINT="$PWD/semanticflow-av2-v2-e17.safetensors"
python eval.py checkpoint="$CHECKPOINT" dataset_path="$SENSOR" av2_mode=val
```

For the AV2 v2 test split, follow the [full-split export guide](MODEL_CARD.md#full-split-export). The archived metadata and its `supervised_flag` setting are documented there.

## Export predictions

> [!WARNING]
> [save.py](save.py) opens the HDF5 files in **read/write mode**. The [prediction writer](src/predictions.py) saves motion and `est_label0` for each scan with a successor in the same scene. Use a fresh copy for each run, with enough free space for the split and the exported point clouds. The writer protects ground-truth `flow` and stops if a prediction field already exists. Set `overwrite=true` only to replace predictions in a working copy.

Here `dataset_path` points directly to the **copied split**. The example stores motion as `flow_est` and exports instance colors to PLY with [visualization_save.py](tools/visualization_save.py).

```bash
WORK=$(mktemp -d "$PWD/predictions.XXXXXXXX") &&
  cp -RL "$SENSOR/val" "$WORK/val" &&
  python save.py checkpoint="$CHECKPOINT" dataset_path="$WORK/val" res_name=flow_est &&
  python tools/visualization_save.py --data_dir "$WORK/val" \
    --res_name est_label0 --start_id 0 --output_dir "$WORK/ply"
```

See the [tools guide](tools/README.md) for interactive visualization, SUSCape export and checkpoint conversion.

## Acknowledgements

SemanticFlow builds on [SeFlow](https://github.com/KTH-RPL/SeFlow) and [DeFlow](https://github.com/KTH-RPL/DeFlow). We thank their authors for sharing the models, data pipeline and evaluation tools.
