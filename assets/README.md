# Running SemanticFlow

For a single pair on CPU, use the [inference quick start](../README.md#try-the-av2-v2-weights). It does not require these extensions.

For the full training and evaluation pipeline, start with the [installation guide](../README.md#set-up-the-environment). These commands use the repository root as the working directory.

## Check the environment

After compiling the CUDA extensions, verify that the active Python environment can import all three. The test suite uses synthetic scans and runs on the CPU.

```bash
python -c "import torch, lightning; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), lightning.__version__)"
python -c "import torch, mmcv._ext, chamfer3D, pointnet2_cuda"
python -m unittest discover -s tests -v
```

If `nvcc` uses a different host compiler from PyTorch, set `CC` and `CXX` to a matching pair before compiling. For example, on a machine with GCC 11 installed, run `export CC=gcc-11 CXX=g++-11`.

## Docker

The [Dockerfile](../Dockerfile) builds the current checkout with [micromamba](https://micromamba-docker.readthedocs.io/en/latest/advanced_usage.html#adding-micromamba-to-an-existing-docker-image) and the CUDA toolkit in [environment.yaml](../environment.yaml). Set `TORCH_CUDA_ARCH_LIST` at build time for your GPU. The example targets compute capability 7.0.

```bash
docker build --build-arg TORCH_CUDA_ARCH_LIST=7.0 -t semanticflow .
docker run --rm --gpus all semanticflow python -m unittest discover -s tests -v
```

To train, mount the processed directory read-only and keep logs on the host. Point `SENSOR` inside the container at `/data/sensor` and run the [training example](../README.md#train). Create a separate writable copy for pseudo-label generation or prediction export.

```bash
mkdir -p logs
docker run --rm -it --gpus all --shm-size=8g \
  -v "$SENSOR:/data/sensor:ro" -v "$PWD/logs:/workspace/SemanticFlow/logs" \
  -e SENSOR=/data/sensor semanticflow
```

## Slurm

Submit each job from the repository root with the corresponding environment active. The examples assume the compute nodes can access the same environment and data paths. Adjust the resource requests to match your cluster.

1. In `dataprocess`, set `AV2` as in the [data guide](../dataprocess/README.md). Submit `AV2="$AV2" sbatch assets/slurm/0_process.sh train val` to convert the two splits.
2. After conversion, activate `seflow` and set `SENSOR="$AV2/preprocess/sensor"`. The following example previews two jobs for the first 100 training scenes. Set `--total` to the number of scenes you need, then remove `--dry_run` to submit. The jobs write pseudo-labels in place.
3. Once all labels are ready, submit `SENSOR="$SENSOR" sbatch assets/slurm/1_train.sh`. This uses the SemanticFlow training example. The original [SeFlow](https://github.com/KTH-RPL/SeFlow) scripts used a different set of losses.
4. After training, submit `SENSOR="$SENSOR" CHECKPOINT="$CHECKPOINT" sbatch assets/slurm/2_eval.sh` with the trained checkpoint path.

```bash
python assets/slurm/dufolabel_sbatch.py --data_dir "$SENSOR/train" \
  --total 100 --split 50 --dry_run
```

The CUDA directory retains the [SeFlow Chamfer distance implementation](cuda/chamfer3D) and [OpenMMLab MMCV operators](cuda/mmcv). The [PointNet2 extension](../pointnet2) provides neighborhood queries and grouping for the smoothness loss.
