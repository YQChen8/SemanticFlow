"""
# Created: 2023-08-09 10:28
# Copyright (C) 2023-now, RPL, KTH Royal Institute of Technology
# Author: Qingwen Zhang  (https://kin-zhang.github.io/)
#
# This file is part of DeFlow (https://github.com/KTH-RPL/DeFlow).
# If you find this repo helpful, please cite the respective publication as 
# listed on the above website.

# Description: Output the evaluation results, go for local evaluation or online evaluation
"""

from torch.utils.data import DataLoader
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger
import hydra, wandb
from pathlib import Path
from hydra.core.hydra_config import HydraConfig
from src.dataset import HDF5Dataset
from src.inference import load_for_export

def precheck_cfg_valid(cfg):
    if cfg.av2_mode not in ("val", "test"):
        raise ValueError("av2_mode must be val or test.")
    if cfg.wandb_mode not in ("offline", "online", "disabled"):
        raise ValueError("wandb_mode must be offline, online or disabled.")
    if not (Path(cfg.dataset_path) / cfg.av2_mode).is_dir():
        raise ValueError(f"Dataset {cfg.dataset_path}/{cfg.av2_mode} does not exist. Please check the path.")
    if cfg.supervised_flag not in [True, False]:
        raise ValueError(f"Supervised flag {cfg.supervised_flag} is not valid. Please set it to True or False.")
    if cfg.leaderboard_version not in [1, 2]:
        raise ValueError(f"Leaderboard version {cfg.leaderboard_version} is not valid. Please set it to 1 or 2.")
    return cfg

@hydra.main(version_base=None, config_path="conf", config_name="eval")
def main(cfg):
    precheck_cfg_valid(cfg)
    pl.seed_everything(cfg.seed, workers=True)
    output_dir = HydraConfig.get().runtime.output_dir
    
    if not Path(cfg.checkpoint).is_file():
        raise FileNotFoundError(f"Checkpoint {cfg.checkpoint} does not exist.")
        
    mymodel, frames = load_for_export(cfg)
    print(f"Loaded {cfg.model.name} from {cfg.checkpoint}")

    logger = False
    if cfg.wandb_mode != "disabled":
        logger = WandbLogger(
            save_dir=output_dir,
            project="semantic-flow-eval",
            name=cfg.output,
            offline=cfg.wandb_mode == "offline",
        )

    dataset = HDF5Dataset(
        Path(cfg.dataset_path) / cfg.av2_mode,
        n_frames=frames,
        eval=True,
        leaderboard_version=cfg.leaderboard_version,
    )
    trainer = pl.Trainer(logger=logger, devices=1)
    trainer.validate(model=mymodel, dataloaders=DataLoader(dataset, batch_size=1, shuffle=False))
    if cfg.wandb_mode != "disabled":
        wandb.finish()


if __name__ == "__main__":
    main()
