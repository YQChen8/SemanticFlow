"""Inference without distributing a test checkpoint or any recorded scans."""

from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from src.inference import ARCHITECTURE, load_for_export, load_model, predict_pair
from src.models import DeFlow


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "synthetic.safetensors"
        cls.meta = {"architecture": ARCHITECTURE, "num_frames": "2",
                    "num_iters": "2", "epoch": "17", "format": "pt"}
        cls.reference = DeFlow(num_iters=2).eval()
        save_file(cls.reference.state_dict(), str(cls.path), metadata=cls.meta)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_restore_exact_weights(self):
        model = load_model(self.path)
        self.assertFalse(model.training)
        self.assertEqual(model.head.num_iters, 2)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, self.reference.state_dict()[key]), key)

    def test_reject_unexpected_format_or_metadata(self):
        with self.assertRaises(ValueError):
            load_model(self.path.with_suffix(".ckpt"))
        wrong = self.path.with_name("incomplete.safetensors")
        for meta, msg in ((dict(self.meta, num_frames="3"), "two-frame"), (self.meta, "Missing")):
            save_file({"unknown": torch.zeros(2)}, str(wrong), metadata=meta)
            with self.assertRaisesRegex(ValueError, msg):
                load_model(wrong)

    def test_reject_wrong_shape_and_nonfinite(self):
        state = self.reference.state_dict()
        key = next(k for k, v in state.items() if v.is_floating_point() and v.numel() > 1)
        wrong = self.path.with_name("bad.safetensors")
        for value, msg in ((torch.zeros(1), "shape"),
                           (torch.full_like(state[key], float("nan")), "Nonfinite")):
            save_file({**state, key: value}, str(wrong), metadata=self.meta)
            with self.assertRaisesRegex(ValueError, msg):
                load_model(wrong)

    @torch.inference_mode()
    def test_pair_matches_native_pose_precision_and_point_order(self):
        src = torch.tensor([[2., 0., 0.], [68., 0., 0.], [3., 0., 0.], [3.11, .01, 0.]])
        tgt = src[2:] + .1
        gm0 = torch.tensor([True, False, False, False])
        gm1 = torch.zeros(2, dtype=torch.bool)
        pose0 = torch.eye(4)
        pose0[:2, 3] = torch.tensor([3052., -1100.25])
        pose1 = pose0.clone()
        pose1[:2, :2] = torch.tensor([[.8, -.6], [.6, .8]])
        pose1[:2, 3] += torch.tensor([.125, -.25])
        model = load_model(self.path)
        pred = predict_pair(model, src, tgt, pose0, pose1, gm0, gm1)
        result = self.reference({"pc0": src[~gm0][None], "pc1": tgt[None],
                                 "pose0": pose0[None], "pose1": pose1[None]})
        from src.models.basic import cal_pose0to1
        transform = cal_pose0to1(pose0, pose1)
        rigid = src @ transform[:3, :3].T + transform[:3, 3] - src
        expected = rigid.clone()
        expected[2:] += result["flow"][0]
        self.assertTrue(torch.equal(pred["flow"], expected))
        self.assertTrue(torch.equal(pred["flow_av2_v2"], expected - rigid))
        self.assertEqual(pred["instance_slot"][:2].tolist(), [-1, -1])
        self.assertTrue(torch.equal(pred["instance_slot"][2:], result["masks0"][0].argmax(1)))

    def test_invalid_pair_inputs(self):
        src = torch.zeros(3, 3)
        mask = torch.zeros(3, dtype=torch.bool)
        pose = torch.eye(4)
        for bad in ({"pc0": src[:, :2]}, {"gm1": mask.int()}, {"gm0": mask[1:]},
                    {"pose0": torch.eye(3)}, {"pose1": pose * -1},
                    {"pose1": torch.diag(torch.tensor([-1., 1., 1., 1.]))}):
            args = dict(pc0=src, pc1=src, pose0=pose, pose1=pose, gm0=mask, gm1=mask)
            with self.assertRaises(ValueError):
                predict_pair(self.reference, **{**args, **bad})

    def test_exporters_use_release_geometry(self):
        from hydra import compose, initialize_config_dir

        directory = str(Path(__file__).resolve().parents[1] / "conf")
        with initialize_config_dir(version_base=None, config_dir=directory):
            for name in ("eval", "save", "suscape"):
                with self.subTest(name=name):
                    cfg = compose(config_name=name)
                    cfg.checkpoint = str(self.path)
                    model, frames = load_for_export(cfg)
                    self.assertEqual(frames, 2)
                    self.assertEqual(model.model.head.num_iters, 2)
                    self.assertEqual(cfg.model.target.grid_feature_size, [512, 512, 1])
                    self.assertFalse(model.training)
                    self.assertTrue(torch.equal(next(model.model.parameters()),
                                                next(self.reference.parameters())))


if __name__ == "__main__":
    unittest.main()
