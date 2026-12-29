"""
# Created: 2023-12-26 12:41
# Copyright (C) 2023-now, RPL, KTH Royal Institute of Technology
# Author: Qingwen Zhang  (https://kin-zhang.github.io/)
#
# This file is part of DeFlow (https://github.com/KTH-RPL/DeFlow).
# If you find this repo helpful, please cite the respective publication as 
# listed on the above website.

# Description: produce flow based on model predict and write into the dataset, 
#              then use `tools/visualization.py` to visualize the flow.
"""

from pathlib import Path

import hydra
import lightning.pytorch as pl
from omegaconf import DictConfig
import torch
from torch.utils.data import DataLoader, Subset

from src.dataset import HDF5Dataset
from src.frame_index import pair_indices
from src.predictions import validate_flow_name
from src.trainer import ModelWrapper


@hydra.main(version_base=None, config_path="conf", config_name="save")
def main(cfg):
    pl.seed_everything(cfg.seed, workers=True)
    if not Path(cfg.checkpoint).is_file():
        raise FileNotFoundError(f"Checkpoint {cfg.checkpoint} does not exist.")

    if cfg.res_name is None:
        cfg.res_name = Path(cfg.checkpoint).stem
    validate_flow_name(cfg.res_name)
    print(f"Writing {cfg.res_name} to the working copy at {cfg.dataset_path}.")

    checkpoint_params = DictConfig(torch.load(cfg.checkpoint, map_location="cpu")["hyper_parameters"])
    cfg.output = checkpoint_params.cfg.output
    cfg.model.update(checkpoint_params.cfg.model)
    model = ModelWrapper.load_from_checkpoint(cfg.checkpoint, cfg=cfg, eval=True)

    dataset = HDF5Dataset(cfg.dataset_path, n_frames=checkpoint_params.cfg.get("num_frames", 2))
    pairs = Subset(dataset, pair_indices(dataset.data_index))
    if not pairs:
        raise ValueError("No consecutive scans found in the supplied split.")
    trainer = pl.Trainer(logger=False, devices=1)
    trainer.test(model=model, dataloaders=DataLoader(pairs, batch_size=1, shuffle=False))


if __name__ == "__main__":
    main()
