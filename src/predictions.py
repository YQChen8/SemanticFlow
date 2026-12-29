"""Restore predictions to the input scan and export them to a working copy."""

import h5py
import numpy as np
import torch


_INPUT_FIELDS = {
    "lidar", "ground_mask", "pose", "flow", "flow_is_valid",
    "flow_category_indices", "ego_motion", "eval_mask", "label", "dufo_label",
}


def validate_flow_name(name):
    if (not isinstance(name, str) or not name.strip() or "/" in name or "\x00" in name
            or name in _INPUT_FIELDS or name in {".", "..", "est_label0"}):
        raise ValueError("Choose a separate prediction field such as res_name=flow_est.")


def restore_predictions(pose_flow, ground_mask, result, include_labels=True):
    """The decoder indexes the non-ground points that survived voxelization."""
    indices = torch.where(~ground_mask)[0]
    if "pc0_valid_point_idxes" in result:
        indices = indices[result["pc0_valid_point_idxes"]]
    flow = pose_flow.clone()
    flow[indices] += result["flow"]
    labels = None
    if include_labels and "masks0" in result:
        labels = flow.new_zeros(flow.size(0))
        labels[indices] = result["masks0"].argmax(dim=1).to(labels.dtype)
    return flow, labels


def write_predictions(frame, name, flow, labels, overwrite=False):
    """Check both fields before writing either. Never replace input datasets."""
    validate_flow_name(name)
    predictions = {name: flow}
    if labels is not None:
        predictions["est_label0"] = labels

    count = frame["lidar"].shape[0]
    for key, values in predictions.items():
        expected = (count, 3) if key == name else (count,)
        if tuple(values.shape) != expected:
            raise ValueError(f"Expected {key} shape {expected}, got {tuple(values.shape)}.")
        if key in frame:
            if overwrite is not True:
                raise FileExistsError(
                    f"{frame.name}/{key} already exists. Use a fresh copy or set overwrite=true."
                )
            if not isinstance(frame.get(key, getlink=True), h5py.HardLink):
                raise ValueError(f"Refusing to follow a link at {frame.name}/{key}.")
            dataset = frame[key]
            if (not isinstance(dataset, h5py.Dataset) or dataset.shape != expected
                    or dataset.dtype != np.float32 or h5py.h5o.get_info(dataset.id).rc != 1):
                raise ValueError(f"Refusing to overwrite incompatible field {frame.name}/{key}.")

    for key, values in predictions.items():
        data = values.detach().cpu().numpy().astype(np.float32, copy=False)
        if key in frame:
            frame[key][...] = data
        else:
            frame.create_dataset(key, data=data)
