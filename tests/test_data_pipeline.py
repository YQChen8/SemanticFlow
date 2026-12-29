"""Small CPU checks using only synthetic scans, never a user's dataset."""

import pickle
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from dataprocess.misc_data import create_reading_index
from src.dataset import HDF5Dataset
from src.frame_index import pair_indices
from src.predictions import restore_predictions, write_predictions


class DataPipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = self.root / "example.h5"
        with h5py.File(self.scene, "w") as f:
            for ts in ("9", "10", "11"):
                frame = f.create_group(ts)
                frame["lidar"] = np.full((4, 3), int(ts), dtype=np.float32)
                frame["ground_mask"] = [True, False, False, False]
                frame["pose"] = np.eye(4, dtype=np.float32)
                frame["dufo_label"] = np.zeros(4, dtype=np.uint8)
            f["9/flow"] = np.zeros((4, 3), dtype=np.float32)
            f["9/flow_is_valid"] = np.ones(4, dtype=bool)
            f["9/flow_category_indices"] = np.zeros(4, dtype=np.uint8)
        create_reading_index(self.root)
        with (self.root / "index_eval.pkl").open("wb") as f:
            pickle.dump([["example", "9"]], f)

    def test_relative_eval_path_and_numeric_timestamps(self):
        import os

        dataset = HDF5Dataset(os.path.relpath(self.root), eval=True)
        self.assertEqual(len(dataset), 1)
        frame = dataset[0]
        self.assertTrue((frame["pc0"] == 9).all())
        self.assertTrue((frame["pc1"] == 10).all())
        self.assertTrue(frame["eval_mask"].all())
        self.assertEqual(HDF5Dataset(self.root)[-1]["timestamp"], "10")

    def test_pair_indices_keep_original_ids_and_skip_scene_boundaries(self):
        index = [("a", "1"), ("a", "2"), ("b", "3"), ("c", "4"), ("c", "5")]
        self.assertEqual(pair_indices(index), [0, 3])
        self.assertEqual(pair_indices(index, start=1), [3])
        with self.assertRaises(ValueError):
            pair_indices(index, start=-1)

    def test_restore_masks_and_out_of_range_points(self):
        pose = torch.ones(4, 3)
        ground = torch.tensor([True, False, False, False])
        prediction = {
            "flow": torch.full((2, 3), 2.0),
            "masks0": torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "pc0_valid_point_idxes": torch.tensor([2, 0]),
        }
        flow, labels = restore_predictions(pose, ground, prediction)
        self.assertEqual(flow[:, 0].tolist(), [1, 3, 1, 3])
        self.assertEqual(labels.tolist(), [0, 2, 0, 1])
        self.assertTrue((pose == 1).all())
        flow, labels = restore_predictions(pose, ground, {"flow": torch.ones(3, 3)})
        self.assertEqual(flow[:, 0].tolist(), [1, 2, 2, 2])
        self.assertIsNone(labels)

    def test_export_protects_source_fields_even_with_overwrite(self):
        with h5py.File(self.scene, "r+") as f:
            frame = f["9"]
            flow, labels = torch.ones(4, 3), torch.ones(4)
            frame["alias"] = frame["flow"]
            frame["soft_alias"] = h5py.SoftLink("/9/flow")
            for name in ("flow", "pose", "lidar", "label", "est_label0", "/9/flow", "",
                         "alias", "soft_alias"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    write_predictions(frame, name, flow, labels, overwrite=True)
            with self.assertRaises(ValueError):
                write_predictions(frame, "flow_est", flow, labels[:3])
            self.assertNotIn("flow_est", frame)
            write_predictions(frame, "flow_est", flow, labels)
            with self.assertRaises(FileExistsError):
                write_predictions(frame, "other_flow", flow, labels)
            self.assertNotIn("other_flow", frame)
            write_predictions(frame, "flow_est", 2 * flow, 2 * labels, overwrite=True)
            np.testing.assert_array_equal(frame["flow"][:], 0)
            np.testing.assert_array_equal(frame["flow_est"][:], 2)
            np.testing.assert_array_equal(frame["est_label0"][:], 2)

    def test_flow_arrows_ignore_static_points(self):
        import open3d as o3d
        from tools.visualization_save import save_flow_arrows

        points = np.zeros((4, 3))
        flow = np.array([[0., 0., 1.], [0., 0., -1.], [1., 0., 0.], [0., 0., 0.]])
        path = str(self.root / "arrows.ply")
        save_flow_arrows(points, flow, points, np.linalg.norm(flow, axis=1) > 0.1, path)
        vertices = np.asarray(o3d.io.read_triangle_mesh(path).vertices)
        self.assertTrue(np.isfinite(vertices).all())
        self.assertLess(vertices[:, 2].min(), -0.14)
        self.assertGreater(vertices[:, 2].max(), 0.14)
        self.assertGreater(vertices[:, 0].max(), 0.14)

    def test_cluster_empty_and_sparse_frames(self):
        from process import run_cluster

        with h5py.File(self.scene, "r+") as f:
            f["10/dufo_label"][0] = 1
        run_cluster(str(self.root))
        with h5py.File(self.scene, "r") as f:
            for frame in f.values():
                np.testing.assert_array_equal(frame["label"][:], 0)

    def test_export_unlabeled_scan_as_ply(self):
        import open3d as o3d
        from tools.visualization_save import vis

        with h5py.File(self.scene, "r+") as f:
            for ts in ("9", "10"):
                write_predictions(f[ts], "flow_est", torch.zeros(4, 3), torch.tensor([0, 1, 1, 2]))
        vis(str(self.root), "est_label0", output_dir=str(self.root))
        self.assertFalse((self.root / "pc0_2.ply").exists())
        cloud = o3d.io.read_point_cloud(str(self.root / "pc0_1.ply"))
        np.testing.assert_array_equal(np.asarray(cloud.points), 10)
        colors = np.asarray(cloud.colors)
        np.testing.assert_allclose(colors[0], 0.5, atol=1 / 255)
        np.testing.assert_array_equal(colors[1], colors[2])
        self.assertFalse(np.allclose(colors[1], colors[3]))


if __name__ == "__main__":
    unittest.main()
