"""Check configuration and the two prediction heads without launching CUDA kernels."""

import unittest
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch

from src.models.basic.decoder import MaskConvGRUDecoder
from src.trainer import ModelWrapper


class ModelTest(unittest.TestCase):
    def test_checkpoint_geometry_overrides_defaults(self):
        config_dir = str(Path(__file__).resolve().parents[1] / "conf")
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            train = compose(config_name="config", overrides=[
                "model.target.num_iters=2", "voxel_size=[0.4,0.4,6]",
                "add_seloss={chamfer_dis:1.0,rigid_loss:1.0}",
            ])
            OmegaConf.resolve(train)
            model = ModelWrapper(train)
            for name in ("eval", "save", "suscape"):
                with self.subTest(name=name):
                    config = compose(config_name=name, overrides=["checkpoint=synthetic.ckpt"])
                    config.model.update(train.model)
                    target = ModelWrapper(config, eval=True)
                    self.assertEqual(target.model.head.num_iters, 2)
                    self.assertEqual(config.model.target.grid_feature_size, [256, 256, 1])
                    target.load_state_dict(model.state_dict(), strict=True)

    def test_flow_and_instance_decoder(self):
        torch.manual_seed(42)
        decoder = MaskConvGRUDecoder(num_iters=2)
        points = {
            "point_offsets": torch.randn(3, 3),
            "voxel_coords": torch.tensor([[0, 0, 1], [0, 2, 2], [0, 1, 2]]),
        }
        flows, masks = decoder(torch.randn(1, 64, 3, 3), torch.randn(1, 64, 3, 3), [points])
        self.assertEqual(flows[0].shape, (3, 3))
        self.assertEqual(masks[0].shape, (3, 64))
        torch.testing.assert_close(masks[0].sum(dim=1), torch.ones(3))
        (flows[0].square().mean() + masks[0][:, 0].mean()).backward()
        for param in decoder.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())


if __name__ == "__main__":
    unittest.main()
