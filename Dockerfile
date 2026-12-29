FROM mambaorg/micromamba:2.10.0 AS mamba
FROM ubuntu:22.04

COPY --from=mamba /bin/micromamba /usr/local/bin/micromamba
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential ca-certificates git libgl1 libglib2.0-0 libgomp1 libx11-6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/SemanticFlow
ENV MAMBA_ROOT_PREFIX=/opt/micromamba
COPY environment.yaml ./
RUN CONDA_OVERRIDE_CUDA=11.7 micromamba create --yes --file environment.yaml && micromamba clean --all --yes
ENV PATH=/opt/micromamba/envs/seflow/bin:$PATH \
    CUDA_HOME=/opt/micromamba/envs/seflow \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Build against the checked-out source without requiring a GPU during docker build.
ARG TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6+PTX"
ARG MAX_JOBS=2
COPY assets/cuda/ assets/cuda/
COPY pointnet2/ pointnet2/
RUN (cd assets/cuda/mmcv && python setup.py install) \
    && (cd assets/cuda/chamfer3D && python setup.py install) \
    && (cd pointnet2 && python setup.py install) \
    && python -c "import torch, mmcv._ext, chamfer3D, pointnet2_cuda"

COPY . .
CMD ["/bin/bash"]
