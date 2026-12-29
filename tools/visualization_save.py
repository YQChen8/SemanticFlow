"""
# Created: 2023-11-29 21:22
# Copyright (C) 2023-now, RPL, KTH Royal Institute of Technology
# Author: Qingwen Zhang  (https://kin-zhang.github.io/)
#
# This file is part of DeFlow (https://github.com/KTH-RPL/DeFlow).
# If you find this repo helpful, please cite the respective publication as 
# listed on the above website.
# 
# Description: Save scene flow dataset after preprocess.
"""

import colorsys
import numpy as np
import fire, time
import open3d as o3d
import os, sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(BASE_DIR)
from src.frame_index import pair_indices
from src.utils.mics import HDF5Data, flow_to_rgb
from src.utils.o3d_view import color_map

def save_point_cloud(pcd, filename):
    """Save the point cloud to a file."""
    if not o3d.io.write_point_cloud(filename, pcd):
        raise OSError(f"Could not write {filename}.")

def check_flow(
    data_dir: str = "data/av2/preprocess/sensor/val",
    res_name: str = "flow",  # "flow", "flow_est"
    start_id: int = 0,
    output_dir: str = "output",  # Directory to save point clouds
):
    os.makedirs(output_dir, exist_ok=True)  # Create output directory if it doesn't exist
    dataset = HDF5Data(data_dir, vis_name=res_name, flow_view=True)

    for data_id in pair_indices(dataset.data_index, start_id):
        data = dataset[data_id]
        now_scene_id = data['scene_id']
        print(f"Processing id: {data_id}, scene_id: {now_scene_id}, timestamp: {data['timestamp']}")

        gm0 = data['gm0']
        pc0 = data['pc0'][~gm0]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pc0[:, :3])
        pcd.paint_uniform_color([1.0, 0.0, 0.0])  # red: pc0

        pc1 = data['pc1']
        pcd1 = o3d.geometry.PointCloud()
        pcd1.points = o3d.utility.Vector3dVector(pc1[:, :3][~data['gm1']])
        pcd1.paint_uniform_color([0.0, 1.0, 0.0])  # green: pc1

        pcd2 = o3d.geometry.PointCloud()
        pcd2.points = o3d.utility.Vector3dVector(pc0[:, :3] + data[res_name][~gm0])
        pcd2.paint_uniform_color([0.0, 0.0, 1.0])  # blue: pc0 + flow

        # Save point clouds
        save_point_cloud(pcd, os.path.join(output_dir, f"pc0_{data_id}.ply"))
        save_point_cloud(pcd1, os.path.join(output_dir, f"pc1_{data_id}.ply"))
        save_point_cloud(pcd2, os.path.join(output_dir, f"pc0_flow_{data_id}.ply"))

def instance_colors(labels):
    """Map the observed instance IDs to the original HSV palette in scan order."""
    unique, inverse = np.unique(labels.astype(int), return_inverse=True)
    palette = [
        colorsys.hsv_to_rgb(i / len(unique), 0.9, 0.8) if label > 0 else (0.5, 0.5, 0.5)
        for i, label in enumerate(unique)
    ]
    return np.asarray(palette)[inverse]


def save_flow_arrows(points, flow, colors, dynamic, filename):
    """Orient Open3D's +Z arrow along each nonzero dynamic displacement."""
    mesh = o3d.geometry.TriangleMesh()
    for i in np.flatnonzero(dynamic):
        direction = flow[i] / np.linalg.norm(flow[i])
        axis = np.cross([0.0, 0.0, 1.0], direction)
        sine = np.linalg.norm(axis)
        if sine > 1e-8:
            rotation = axis / sine * np.arctan2(sine, direction[2])
        else:
            rotation = [np.pi if direction[2] < 0 else 0.0, 0.0, 0.0]
        arrow = o3d.geometry.TriangleMesh.create_arrow(
            cone_radius=0.025, cone_height=0.05, cylinder_radius=0.0125, cylinder_height=0.1
        )
        arrow.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle(rotation), center=(0, 0, 0))
        arrow.translate(points[i, :3])
        arrow.paint_uniform_color(colors[i])
        mesh += arrow
    if not mesh.is_empty() and not o3d.io.write_triangle_mesh(filename, mesh):
        raise OSError(f"Could not write {filename}.")


def vis(
    data_dir: str = "data/av2/preprocess/sensor/val",
    res_name: str = "flow",  # "flow", "flow_est"
    start_id: int = 0,
    output_dir: str = "output",
    save_arrows: bool = True,
):
    os.makedirs(output_dir, exist_ok=True)  # Create output directory if it doesn't exist
    dataset = HDF5Data(data_dir, vis_name=res_name, flow_view=True)

    for data_id in pair_indices(dataset.data_index, start_id):
        data = dataset[data_id]
        now_scene_id = data['scene_id']
        print(f"Processing id: {data_id}, scene_id: {now_scene_id}, timestamp: {data['timestamp']}")

        pc0 = data["pc0"][:, :3]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pc0)
        if res_name in ("dufo_label", "label"):
            labels = data[res_name].astype(int)
            colors = np.asarray(color_map)[labels % len(color_map)]
            colors[labels <= 0] = [0.5, 0.5, 0.5]
        elif res_name == "est_label0":
            colors = instance_colors(data[res_name])
        else:
            ego_pose = np.linalg.inv(data["pose1"]) @ data["pose0"]
            pose_flow = pc0 @ ego_pose[:3, :3].T + ego_pose[:3, 3] - pc0
            flow = data[res_name] - pose_flow
            colors = flow_to_rgb(flow) / 255.0
            dynamic = np.linalg.norm(flow, axis=1) > 0.1
            colors[~dynamic] = [1, 1, 1]
            colors[data["gm0"]] = [0.7, 0.7, 0.7]
            if save_arrows:
                save_flow_arrows(pc0, flow, colors, dynamic,
                                 os.path.join(output_dir, f"pc0_flow_arrows_{data_id}.ply"))
        pcd.colors = o3d.utility.Vector3dVector(colors)
        save_point_cloud(pcd, os.path.join(output_dir, f"pc0_{data_id}.ply"))
        pcd.paint_uniform_color([0.5, 0.5, 0.5])
        save_point_cloud(pcd, os.path.join(output_dir, f"pc0_gray_{data_id}.ply"))


if __name__ == '__main__':
    start_time = time.time()
    # fire.Fire(check_flow)
    fire.Fire(vis)
    print(f"Time used: {time.time() - start_time:.2f} s")
