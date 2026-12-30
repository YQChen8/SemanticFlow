"""Load the AV2 release without a training checkpoint or experiment tracker."""

from pathlib import Path

import torch


RELEASE = "semanticflow-av2-v2-e17.safetensors"
SHA256 = "ca48c4f4fb853c6b0c8e3269eca0aaefec48f70fb951a7f2cc8770bd2c3be780"
ARCHITECTURE = "SemanticFlow-DeFlow-GRU"
VOXEL = (0.2, 0.2, 6)
RANGE = (-51.2, -51.2, -3, 51.2, 51.2, 3)


def _read(path):
    from safetensors import safe_open

    path = Path(path)
    if path.suffix.lower() != ".safetensors":
        raise ValueError("Pass an inference-only .safetensors file.")
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
        if (meta.get("architecture") != ARCHITECTURE or meta.get("num_frames") != "2"
                or meta.get("num_iters") != "2" or not meta.get("epoch", "").isdigit()):
            raise ValueError("Expected a two-frame, two-iteration SemanticFlow checkpoint.")
        state = {key: reader.get_tensor(key) for key in reader.keys()}
    return state, int(meta["epoch"])


def _restore(model, state):
    expected = model.state_dict()
    if expected.keys() != state.keys():
        raise ValueError("Missing or unexpected model tensors.")
    for key, value in state.items():
        if expected[key].dtype != value.dtype or expected[key].shape != value.shape:
            raise ValueError(f"Incorrect shape or dtype for {key}.")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite values in {key}.")
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_model(path, device="cpu"):
    """Return the original two-head network with AV2 geometry and no optimizer."""
    from .models import DeFlow

    state, _ = _read(path)
    model = DeFlow(voxel_size=list(VOXEL), point_cloud_range=list(RANGE),
                   grid_feature_size=[512, 512], decoder_option="gru", num_iters=2)
    return _restore(model, state).to(device)


def load_for_export(cfg):
    """Build the same wrapper for AV2 evaluation and the visualization exporters."""
    from omegaconf import DictConfig
    from .trainer import ModelWrapper

    path = Path(cfg.checkpoint)
    release = path.suffix.lower() == ".safetensors"
    if release:
        state, epoch = _read(path)
        cfg.model = {
            "name": "deflow",
            "target": {"_target_": "src.models.DeFlow", "decoder_option": "gru", "num_iters": 2,
                       "voxel_size": list(VOXEL), "point_cloud_range": list(RANGE)},
        }
        name, frames = "semanticflow-av2", 2
    else:
        # The original Lightning path is only for trusted training checkpoints.
        checkpoint = torch.load(path, map_location="cpu")
        params = DictConfig(checkpoint["hyper_parameters"]).cfg
        name, epoch, frames = params.output, checkpoint["epoch"], params.get("num_frames", 2)
        cfg.model.update(params.model)
        del checkpoint
    if "av2_mode" in cfg:
        cfg.output = f"{name}-e{epoch}-{cfg.av2_mode}-v{cfg.leaderboard_version}"
    elif "res_name" in cfg:
        cfg.output = name

    if release:
        wrapper = ModelWrapper(cfg, eval=True)
        _restore(wrapper.model, state)
    else:
        wrapper = ModelWrapper.load_from_checkpoint(cfg.checkpoint, cfg=cfg, eval=True)
    return wrapper.eval(), frames


@torch.inference_mode()
def predict_pair(model, pc0, pc1, pose0, pose1, gm0, gm1):
    """Restore a single pair to source point order with both flow conventions.

    Poses map each LiDAR frame into the shared world frame. Ground masks are
    true on excluded ground points. Slots are per-pair cluster indices.
    """
    from .models.basic import cal_pose0to1

    device = next(model.parameters()).device
    batch = {}
    for i, (points, pose, mask) in enumerate(((pc0, pose0, gm0), (pc1, pose1, gm1))):
        xyz = torch.as_tensor(points, dtype=torch.float32, device=device)
        ground = torch.as_tensor(mask, device=device)
        # Match the native AV2 loader. cal_pose0to1 computes the inverse
        # translation at the input precision before its float64 matrix product.
        # Upcasting preprocessed float32 poses here can change voxel membership.
        pose = torch.as_tensor(pose, device=device)
        if pose.dtype != torch.float32:
            pose = pose.to(torch.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not torch.isfinite(xyz).all():
            raise ValueError(f"pc{i} must be a finite (N, 3) array.")
        if ground.dtype != torch.bool or ground.shape != (len(xyz),):
            raise ValueError(f"gm{i} must be boolean with one entry per point.")
        if pose.shape != (4, 4) or not torch.isfinite(pose).all():
            raise ValueError(f"pose{i} must be a finite 4 by 4 matrix.")
        rotation = pose[:3, :3]
        if (not torch.allclose(pose[3], pose.new_tensor([0, 0, 0, 1]), atol=1e-6)
                or not torch.allclose(rotation.T @ rotation, torch.eye(3, dtype=pose.dtype, device=device), atol=1e-5)
                or torch.linalg.det(rotation) <= 0):
            raise ValueError(f"pose{i} must be a rigid transform.")
        batch[f"pc{i}"] = xyz[~ground].unsqueeze(0)
        batch[f"pose{i}"] = pose.unsqueeze(0)
        if i == 0:
            source, source_rows = xyz, torch.where(~ground)[0]

    result = model(batch)
    pose = cal_pose0to1(batch["pose0"][0], batch["pose1"][0])
    rigid = source @ pose[:3, :3].T + pose[:3, 3] - source
    indices = source_rows[result["pc0_valid_point_idxes"][0]]
    slot = torch.full((len(source),), -1, dtype=torch.long, device=device)
    slot[indices] = result["masks0"][0].argmax(dim=1)
    flow = rigid.clone()
    flow[indices] += result["flow"][0]
    return {"flow": flow, "flow_av2_v2": flow - rigid, "instance_slot": slot}
