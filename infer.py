"""Run the public SemanticFlow weights on one pair, with no Lightning or W&B."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from src.inference import RELEASE, SHA256, load_model, predict_pair


def synthetic_pair():
    rng = np.random.default_rng(17)
    a = rng.normal([8., 1., -.3], [.6, .7, .4], (512, 3)).astype(np.float32)
    b = a + np.array([.1, -.05, 0], dtype=np.float32)
    return dict(pc0=a, pc1=b, pose0=np.eye(4), pose1=np.eye(4),
                gm0=np.zeros(len(a), dtype=bool), gm1=np.zeros(len(b), dtype=bool))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(RELEASE))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", action="store_true", help="run on two synthetic scans")
    source.add_argument("--input", type=Path, help="NPZ with pc0, pc1, pose0, pose1, gm0, gm1")
    parser.add_argument("--output", type=Path, help="new NPZ file, never overwritten")
    args = parser.parse_args()
    if args.output and args.output.suffix != ".npz":
        parser.error("choose an .npz output file")
    if args.output and args.output.exists():
        parser.error("output already exists")
    if not args.weights.is_file():
        parser.error("download the AV2 v2 epoch 17 release first")
    with args.weights.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        parser.error("expected the original AV2 v2 epoch 17 safetensors file")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_model(args.weights, args.device)
    if args.example:
        pair = synthetic_pair()
    else:
        with np.load(args.input, allow_pickle=False) as f:
            pair = {k: f[k] for k in ("pc0", "pc1", "pose0", "pose1", "gm0", "gm1")}
    prediction = predict_pair(model, **pair)
    if not all(torch.isfinite(v).all() for v in prediction.values()):
        raise ValueError("model returned nonfinite predictions")
    for key, array in prediction.items():
        print(key, tuple(array.shape), array.dtype)
    if args.output:
        with args.output.open("xb") as f:
            np.savez_compressed(f, **{k: v.cpu().numpy() for k, v in prediction.items()})


if __name__ == "__main__":
    main()
