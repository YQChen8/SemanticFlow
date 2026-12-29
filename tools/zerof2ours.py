import torch
from pathlib import Path
import numpy as np
import fire, time

def main(
    # download from: https://github.com/kylevedder/zeroflow_weights/tree/master/argo
    model_path: str,
    # download from: https://zenodo.org/records/12632962
    reference_path: str,
    # new output weight file
    output_path: str,
):
    model = torch.load(model_path, map_location="cpu")
    reference = torch.load(reference_path, map_location="cpu")

    ref_model_weight = reference['state_dict']
    real_model_weight = model['state_dict']
    for k in real_model_weight.keys():
        if k not in ref_model_weight.keys():
            raise ValueError(f"Weight {k} is missing from the reference model.")
    
    reference['state_dict'] = real_model_weight
    torch.save(reference, output_path)

if __name__ == '__main__':
    start_time = time.time()
    fire.Fire(main)
    print(f"Time used: {time.time() - start_time:.2f} s")
