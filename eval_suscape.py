"""Export SemanticFlow instance colors for a sequence of SUSCape scans."""

import json
import os
from pathlib import Path

import hydra
import lightning.pytorch as pl
import numpy as np
from omegaconf import DictConfig
import open3d as o3d
import torch

from src.predictions import restore_predictions
from src.trainer import ModelWrapper
from tools.visualization_save import instance_colors, save_point_cloud


def load_pcd(file_path):
    """加载点云数据并返回torch.Tensor格式"""
    pcd = o3d.io.read_point_cloud(file_path)
    points = np.asarray(pcd.points, dtype=np.float32)
    return torch.tensor(points, dtype=torch.float32).unsqueeze(0)  # 转为 torch.Size([1, N, 3])


def load_pose(file_path):
    """加载位姿数据并返回torch.Tensor格式"""
    with open(file_path, 'r') as f:
        data = json.load(f)
        pose_list = data["lidarPose"]
        if len(pose_list) != 16:
            raise ValueError(f"文件 {file_path} 中的位姿数据不是 4x4 矩阵")
        pose = np.array(pose_list, dtype=np.float32).reshape(4, 4)
        return torch.tensor(pose, dtype=torch.float32).unsqueeze(0)  # 转为 torch.Size([1, 4, 4])


def downsample(point_cloud, factor=0.25):
    """
    对点云进行降采样，保留原始点的指定比例。
    :param point_cloud: 输入点云，形状为 torch.Size([1, N, 3])
    :param factor: 降采样比例，例如 0.5 表示保留一半点数
    :return: 降采样后的点云，形状为 torch.Size([1, M, 3])，其中 M = N * factor
    """
    B, N, C = point_cloud.shape  # 获取批次大小、点数和维度
    M = int(N * factor)  # 降采样后点数

    # 随机选择降采样的点的索引
    sampled_indices = torch.randperm(N)[:M].to(point_cloud.device)

    # 根据索引选择点
    downsampled_pcd = point_cloud[:, sampled_indices, :]
    return downsampled_pcd


def ground_filter_adaptive(point_cloud, quantile=0.04, tolerance=0.3):
    """
    使用自适应高度估计法判断地面点
    Args:
        point_cloud: [1, N, 3] 点云数据，torch.Tensor
        quantile: 分位数，用于估计地面高度，例如 0.05 表示 5% 分位数
        tolerance: 容忍范围，即地面高度上下浮动的范围
    Returns:
        ground_mask: [1, N] 布尔掩码，dtype=torch.bool
    """
    # 提取 z 轴坐标
    z = point_cloud[:, :, 2]  # [1, N]

    # Step 1: 估算地面高度（取 z 坐标的低分位数）
    ground_height = torch.quantile(z, quantile)  # 估算地面高度

    # Step 2: 生成地面点布尔掩码
    ground_mask = (z >= ground_height - tolerance) & (z <= ground_height + tolerance)
    
    return ground_mask


def prepare_batch(pcd_dir, pose_dir, batch_size=1, device='cuda'):
    """
    根据点云和位姿路径生成符合网络输入格式的batch，并将数据放到指定设备上。
    确保当前帧和下一帧的数据都不为 None。
    :param pcd_dir: 点云文件目录
    :param pose_dir: 位姿文件目录
    :param batch_size: 每批次大小
    :param device: 数据放置的设备 ('cuda' 或 'cpu')
    :return: 生成的batch数据
    """
    # 获取点云和位姿文件名，并按名称排序
    pcd_files = sorted([f for f in os.listdir(pcd_dir) if f.endswith('.pcd')])
    pose_files = sorted([f for f in os.listdir(pose_dir) if f.endswith('.json')])

    if len(pcd_files) < 2 or len(pose_files) < 2:
        raise ValueError("点云或位姿文件数量不足，至少需要两帧点云和位姿")

    if len(pcd_files) != len(pose_files):
        raise ValueError("点云文件与位姿文件数量不匹配")

    batch = []

    for i in range(len(pcd_files) - 1):  # 注意这里少遍历一帧
        # 构造当前帧和下一帧的路径
        pc0_path = os.path.join(pcd_dir, pcd_files[i])
        pose0_path = os.path.join(pose_dir, pose_files[i])
        pc1_path = os.path.join(pcd_dir, pcd_files[i + 1])
        pose1_path = os.path.join(pose_dir, pose_files[i + 1])

        # 加载当前帧和下一帧的点云与位姿数据
        pc0 = load_pcd(pc0_path)  # torch.Size([1, N, 3])
        pose0 = load_pose(pose0_path)  # torch.Size([1, 4, 4])
        pc1 = load_pcd(pc1_path)  # torch.Size([1, N, 3])
        pose1 = load_pose(pose1_path)  # torch.Size([1, 4, 4])
        # Keep the original half-scan sampling protocol.
        pc0 = downsample(pc0, factor=0.5)
        pc1 = downsample(pc1, factor=0.5)
        gm0 = ground_filter_adaptive(pc0).to(pc0.device)
        gm1 = ground_filter_adaptive(pc1).to(pc0.device)

        # 构建数据字典
        data_dict = {
            'pc0': pc0.to(device),
            'gm0': gm0.to(device),
            'pose0': pose0.to(device),
            'pc1': pc1.to(device),
            'gm1': gm1.to(device),
            'pose1': pose1.to(device),
        }

        # 将当前数据添加到 batch
        batch.append(data_dict)

        # 输出 batch 数据
        if len(batch) == batch_size:
            yield batch
            batch = []

    # 输出剩余不足一个 batch 的数据
    if batch:
        yield batch


def save_pointcloud_with_labels(pc0, final_label, output_dir, file_name):
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(pc0.cpu().numpy())
    cloud.colors = o3d.utility.Vector3dVector(instance_colors(final_label.cpu().numpy()))
    save_point_cloud(cloud, str(Path(output_dir) / file_name))


@hydra.main(version_base=None, config_path="conf", config_name="suscape")
@torch.inference_mode()
def main(cfg):
    pl.seed_everything(cfg.seed, workers=True)
    for name in ("pcd_dir", "pose_dir"):
        if not Path(cfg[name]).is_dir():
            raise FileNotFoundError(f"Missing {name} directory at {cfg[name]}.")
    if not Path(cfg.checkpoint).is_file():
        raise FileNotFoundError(f"Checkpoint {cfg.checkpoint} does not exist.")

    params = DictConfig(torch.load(cfg.checkpoint, map_location="cpu")["hyper_parameters"])
    cfg.model.update(params.cfg.model)
    model = ModelWrapper.load_from_checkpoint(cfg.checkpoint, cfg=cfg, eval=True).cuda().eval()
    for i, batch in enumerate(prepare_batch(cfg.pcd_dir, cfg.pose_dir, batch_size=1)):
        scan, result = model.run_model_wo_ground_data(batch[0])
        if "masks0" not in result:
            raise ValueError("SUSCape instance export requires a checkpoint with instance masks.")
        points = scan["origin_pc0"]
        _, labels = restore_predictions(torch.zeros_like(points), scan["gm0"], result)
        save_pointcloud_with_labels(points, labels, cfg.output_dir, f"scene_{i:04d}.ply")


if __name__ == "__main__":
    main()
