# SemanticFlow on Argoverse 2

[Download weights · 26.37 MiB](https://github.com/YQChen8/SemanticFlow/releases/download/av2-v2-e17/semanticflow-av2-v2-e17.safetensors) · [SHA256SUMS](https://github.com/YQChen8/SemanticFlow/releases/download/av2-v2-e17/SHA256SUMS) · [Run a pair](README.md#try-the-av2-v2-weights) · [Paper](https://arxiv.org/abs/2503.14837)

This release contains the inference tensors from epoch 17 of a SemanticFlow run on [Argoverse 2](https://www.argoverse.org/av2). The network consumes two LiDAR sweeps, estimates 3D displacement for each source point and assigns instance slots. Use it for offline research and reproduction. The synthetic example checks the software path. It does not measure prediction quality.

| Property | Value |
| --- | --- |
| File | `semanticflow-av2-v2-e17.safetensors` · 27,655,084 bytes |
| Contents | 158 model tensors, including normalization buffers. No optimizer, scheduler, training state, scan data or experiment logs |
| Architecture | [DeFlow encoder and backbone](src/models/deflow.py), [joint GRU decoder](src/models/basic/decoder.py), two refinement iterations, 64 instance slots |
| Grid | 512 × 512 pillars at 0.2 × 0.2 × 6 m |
| Extent | x and y in [−51.2, 51.2) m, z in [−3, 3) m in the target frame |
| SHA-256 | `ca48c4f4fb853c6b0c8e3269eca0aaefec48f70fb951a7f2cc8770bd2c3be780` |

## Inputs and outputs

[`infer.py`](infer.py) reads one NumPy `.npz` archive with six arrays. Use the same units and coordinate conventions as the [processed scans](dataprocess/README.md). The scans may have different lengths.

| Key | Shape and type | Meaning |
| --- | --- | --- |
| `pc0`, `pc1` | (N, 3), (M, 3) float | Source and target XYZ in metres, each in its own sensor frame |
| `pose0`, `pose1` | (4, 4) float | Rigid transforms from each sensor to the same world frame |
| `gm0`, `gm1` | (N,), (M,) bool | True for ground points excluded from the network |

The output arrays are in the original order of `pc0`. Let `R, t` denote the rotation and translation of `inv(pose1) @ pose0`. The rigid displacement of a point `p` is `R @ p + t - p`.

| Key | Shape and type | Meaning |
| --- | --- | --- |
| `flow` | (N, 3) float32 | Full displacement in metres. Add this vector to the source coordinates to obtain predicted target coordinates |
| `flow_av2_v2` | (N, 3) float32 | Full displacement minus the rigid displacement, before the AV2 v2 writer converts to float16 |
| `instance_slot` | (N,) int64 | Winning mask slot from 0 to 63. Slots are local to this pair and may change across frames |

Ground points and points outside the voxel grid retain rigid displacement, zero residual flow and slot −1. The older HDF5 visualization format uses zero for excluded slots. Keep the original pose precision when comparing exports. In particular, converting preprocessed float32 poses to float64 before alignment can change pillar membership near voxel boundaries.

### Run your own pair

```bash
python infer.py --input pair.npz --output prediction.npz
```

Use a new output path for every run. The CLI checks the published SHA-256 before loading. The [Python API](src/inference.py) also checks the architecture, tensor names, shapes, dtypes and finiteness.

```python
import numpy as np
from src.inference import RELEASE, load_model, predict_pair

model = load_model(RELEASE, device="cpu")
with np.load("pair.npz", allow_pickle=False) as pair:
    result = predict_pair(model, **{k: pair[k] for k in ("pc0", "pc1", "pose0", "pose1", "gm0", "gm1")})
print(result["flow_av2_v2"].shape)
```

## How we identified the checkpoint

We compared fresh predictions against a retained AV2 v2 test export. The archive contains 4,753 predictions across 150 scenes. For each scene we sorted the [evaluation timestamps](assets/docs/index_eval_v2.pkl), chose the pair at zero-based index `len(timestamps) // 2` and read its successor from the processed sequence.

- **150 pairs, 14,451,696 source points.** PyTorch 2.0 on CPU, original ground masks and float32 poses, two GRU iterations.
- **Mean difference 7.824 × 10⁻⁸ m. Maximum difference 9.766 × 10⁻⁴ m.** We rounded the predicted residuals to float16 as in the [AV2 writer](src/utils/av2_eval.py), converted both sets of vectors to float32, then took the Euclidean norm of each difference. The mean weights each point equally.

This comparison measures agreement with a saved prediction archive. It gives no ground-truth error, official score, ranking or verified submission ID. Results may vary with hardware, arithmetic precision and preprocessing.

The training configuration records `seflowLoss`. The retained archive's `Is Supervised?` metadata is `true`. In this code `supervised_flag` is passed to the [ZIP writer](src/utils/mics.py) and does not change inference. Verify the training labels and challenge rules before declaring a category for any new submission.

## Full-split export

Use the [full environment](README.md#set-up-the-environment) and a processed `test/` split with the matching evaluation index. `SENSOR` is the parent of `test/`. The command below reproduces the historical archive flag. It writes predictions under the sibling `results/` directory. Use a fresh working directory to avoid mixing exports.

```bash
python eval.py checkpoint="$PWD/semanticflow-av2-v2-e17.safetensors" \
  dataset_path="$SENSOR" av2_mode=test leaderboard_version=2 \
  supervised_flag=true wandb_mode=disabled
```

The download contains only inference weights. For the code, review the [license](LICENSE) and [component notices](THIRD_PARTY.md). Obtain any data separately from [Argoverse 2](https://www.argoverse.org/av2) under the provider's terms. See the [paper](https://doi.org/10.1109/IROS61738.2026.11776641) for the method and evaluation protocol.
