"""CPU-only checks for dynamic voxelization and two-frame inference."""

import unittest
from unittest.mock import patch

import torch

from assets.cuda.mmcv import dynamic_scatter
from src.models import DeFlow
from src.models.basic.encoder import DynamicVoxelizer
from src.predictions import restore_predictions


VOXEL_SIZE = [0.2, 0.2, 6.0]
BOUNDS = [-51.2, -51.2, -3.0, 51.2, 51.2, 3.0]


class CPUInferenceTest(unittest.TestCase):
    @torch.inference_mode()
    def test_bounds_padding_and_original_indices(self):
        voxelizer = DynamicVoxelizer(VOXEL_SIZE, BOUNDS).eval()
        points = torch.tensor([
            [-51.2, -51.2, -3.0], [51.2, 0, 0], [0, 51.2, 0],
            [0, 0, 3.0], [0, float("nan"), 0], [3.1, -1.9, 0],
            [0, 0, -3.01], [float("inf"), 0, 0], [51.19, 51.19, 2.99],
        ])
        first, empty = voxelizer(torch.stack([points, torch.full_like(points, float("nan"))]))
        self.assertEqual(first["point_idxes"].tolist(), [0, 5, 8])
        self.assertEqual(first["voxel_coords"].dtype, torch.int32)
        self.assertEqual(first["voxel_coords"].tolist(), [[0, 0, 0], [0, 246, 271], [0, 511, 511]])
        torch.testing.assert_close(first["points"], points[[0, 5, 8]])
        torch.testing.assert_close(first["point_offsets"][1], torch.zeros(3), atol=1e-5, rtol=0)
        self.assertEqual(empty["voxel_coords"].shape, (0, 3))
        self.assertEqual(empty["point_idxes"].numel(), 0)

    @torch.inference_mode()
    def test_scatter_orders_voxels_and_ignores_invalid_rows(self):
        coords = torch.tensor([[0, 7, 5], [0, 2, 9], [0, 7, 5], [-1, 0, 0]], dtype=torch.int32)
        features = torch.tensor([[3., -4.], [-1., 4.], [1., -2.], [9., 9.]])
        for mode, pooled in (("mean", [2., -3.]), ("sum", [4., -6.]), ("max", [3., -2.])):
            with self.subTest(mode=mode):
                values, unique = dynamic_scatter(features, coords, mode)
                self.assertEqual(unique.tolist(), [[0, 2, 9], [0, 7, 5]])
                torch.testing.assert_close(values, torch.tensor([[-1., 4.], pooled]))
        values, unique = dynamic_scatter(features[-1:], coords[-1:], "mean")
        self.assertEqual(values.shape, (0, 2))
        self.assertEqual(unique.shape, (0, 3))

    @torch.inference_mode()
    def test_cpu_forward_and_full_scan_restoration(self):
        model = DeFlow(voxel_size=VOXEL_SIZE, point_cloud_range=BOUNDS,
                       grid_feature_size=[512, 512, 1], decoder_option="gru", num_iters=2).eval()
        scan = torch.tensor([[2., 0., 0.], [0., 0., 0.], [54., 0., 0.],
                             [1., 0., 0.], [1.02, 0.02, 0.], [-51.1, 1., 0.]])
        ground = torch.tensor([True, False, False, False, False, False])
        pose0 = torch.eye(4)
        pose0[0, 3] = -0.5
        batch = {"pc0": scan[~ground][None], "pc1": scan[None],
                 "pose0": pose0[None], "pose1": torch.eye(4)[None]}
        with patch("assets.cuda.mmcv.voxelize._extension", side_effect=AssertionError), \
                patch("assets.cuda.mmcv.scatter_points._extension", side_effect=AssertionError):
            result = {key: value[0] for key, value in model(batch).items()}
        self.assertTrue(all(value.device.type == "cpu" for value in result.values()))
        self.assertEqual(result["pc0_valid_point_idxes"].tolist(), [0, 2, 3])
        self.assertEqual(result["pc1_valid_point_idxes"].tolist(), [0, 1, 3, 4, 5])
        self.assertEqual(result["flow"].shape, (3, 3))
        self.assertTrue(torch.isfinite(result["flow"]).all())
        self.assertEqual(result["masks0"].shape, (3, 64))
        torch.testing.assert_close(result["masks0"].sum(1), torch.ones(3))
        pose_flow = torch.tensor([-.5, 0., 0.]).expand_as(scan)
        torch.testing.assert_close(result["pose_flow"], pose_flow[~ground])
        full, labels = restore_predictions(pose_flow, ground, result)
        torch.testing.assert_close(full[[1, 3, 4]], pose_flow[[1, 3, 4]] + result["flow"])
        torch.testing.assert_close(full[[0, 2, 5]], pose_flow[[0, 2, 5]])
        torch.testing.assert_close(labels[[1, 3, 4]], result["masks0"].argmax(1).float())
        self.assertEqual(labels[[0, 2, 5]].tolist(), [0., 0., 0.])


if __name__ == "__main__":
    unittest.main()
