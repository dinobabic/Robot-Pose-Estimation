"""
Inference script for SE(3) diffusion model on point cloud registration.
Tests the trained model on new point cloud samples.
"""

import os
import sys
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# Add parent directory to path
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_dir)

from diffusion.diffusion_point_cloud.dcp import DCP
from diffusion.diffusion_point_cloud.dataset_pointcloud_registration import PointCloudRegistrationDatasetReal, PointCloudRegistrationDatasetSynthetic
from config import EvalConfig

from dataset.dataset import EDMDatasetSynthetic, EDMDatasetReal

from robot import PandaRobotArm
from renderer.mesh_renderer import PandaMeshRenderer

from options import opts
from diffusion_scheduler import DiffusionScheduler
from diffusion_images.se3_math import se3_log_map, se3_exp_map
from diffusion_images.diffusion_utils import render_robot

import matplotlib.pyplot as plt

urdf_path = os.path.join(root_dir, "urdfs/Panda/panda.urdf")
mesh_base_dir = os.path.join(root_dir, 'urdfs/Panda/meshes/visual')
ee_name = "panda_hand"

mesh_files = [
    mesh_base_dir + "/link0/link0.obj",
    mesh_base_dir + "/link1/link1.obj",
    mesh_base_dir + "/link2/link2.obj",
    mesh_base_dir + "/link3/link3.obj",
    mesh_base_dir + "/link4/link4.obj",
    mesh_base_dir + "/link5/link5.obj",
    mesh_base_dir + "/link6/link6.obj",
    mesh_base_dir + "/link7/link7.obj",
    mesh_base_dir + "/hand/hand.obj",
]

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

robot = PandaRobotArm(urdf_path, ee_name=ee_name, device=device)
renderer = PandaMeshRenderer(robot=robot, mesh_files=mesh_files, device=device, batch_size=1, image_size=(480, 640))



def compute_rotation_error(R_pred, R_gt):
    """Compute rotation error in degrees."""
    if R_pred.dim() == 2:
        R_pred = R_pred.unsqueeze(0)
    if R_gt.dim() == 2:
        R_gt = R_gt.unsqueeze(0)
    
    # R_error = arccos((trace(R_pred^T @ R_gt) - 1) / 2)
    if R_pred.shape[0] > 1:
        # Batch case
        trace = torch.diagonal(torch.bmm(R_pred.transpose(1, 2), R_gt), dim1=1, dim2=2).sum(dim=1)
    else:
        trace = torch.trace(R_pred[0].T @ R_gt[0])
        trace = trace.unsqueeze(0)
    
    trace = torch.clamp(trace / 2, -1, 1)
    angle = torch.acos(trace)
    return torch.rad2deg(angle)


def compute_translation_error(t_pred, t_gt):
    """Compute translation error in mm."""
    if t_pred.dim() == 1:
        t_pred = t_pred.unsqueeze(0)
    if t_gt.dim() == 1:
        t_gt = t_gt.unsqueeze(0)
    
    error = torch.norm(t_pred - t_gt, dim=1) * 1000  # Convert to mm
    return error


def compute_point_cloud_error(src_transformed, model_pcd):
    """Compute Chamfer-like distance between transformed source and model point clouds."""
    # Compute nearest neighbor distance from source to model
    dists_src_to_model = torch.cdist(src_transformed, model_pcd)  # [B, N, M]
    min_dists = torch.min(dists_src_to_model, dim=2)[0]  # [B, N]
    
    # Compute nearest neighbor distance from model to source
    dists_model_to_src = torch.cdist(model_pcd, src_transformed)  # [B, M, N]
    min_dists_reverse = torch.min(dists_model_to_src, dim=2)[0]  # [B, M]
    
    # Chamfer distance (average of both directions)
    chamfer = (min_dists.mean(dim=1) + min_dists_reverse.mean(dim=1)) / 2
    return chamfer * 1000  # Convert to mm

def visualize_point_cloud(points):
        points = points.squeeze(0).detach().cpu().numpy()
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=5)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')

        max_range = (points.max(axis=0) - points.min(axis=0)).max() / 2.0
        mid = points.mean(axis=0)

        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

        plt.savefig(f'{root_dir}/experiments/diffusion/eval/point_cloud.png', dpi=300)


def run_inference():
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    opts.is_test = True
    
    # diffusion configuration
    opts.is_save_res = True
    opts.n_diff_steps = 5
    opts.beta_1 = 0.2
    opts.beta_T = 0.8
    opts.sigma_r = 0.1
    opts.sigma_t = 0.01
    opts.is_add_noise = True
    
    opts.schedule_type = 'cosine'
    
    opts.vs = DiffusionScheduler(opts)
    surrogate_model = DCP(opts)
    surrogate_model.load_state_dict(torch.load(f'{root_dir}/experiments/diffusion/models_point_clouds/model_epoch_20.pth'))
    surrogate_model = surrogate_model.to(device)
    
    # Load dataset configuration
    eval_cfg = EvalConfig()
    eval_cfg.robot = 'panda'
    urdf_path = "/home/dbabic/diffusion-robot-pose/urdfs/Panda/panda.urdf"
    mesh_base_dir = '/home/dbabic/diffusion-robot-pose/urdfs/Panda/meshes/visual'
    eval_cfg.urdf_path = urdf_path
    eval_cfg.ee_name = "panda_hand"
    eval_cfg.mesh_files = [
        mesh_base_dir + f"/link{i}/link{i}.obj" for i in range(8)
    ] + [mesh_base_dir + "/hand/hand.obj"]

    # Create dataset
    print("Loading training dataset...")
    # dataset = PointCloudRegistrationDatasetSynthetic(
    #     '/home/dbabic/synth_dataset/',
    #     'panda_synth_train_dr',
    #     'panda',
    #     eval_cfg,
    #     'cpu',
    #     num_points=1024,
    # )

    dataset = PointCloudRegistrationDatasetReal(
        '/home/dbabic/dataset/real/',
        'panda-3cam_kinect360',
        'panda',
        eval_cfg,
        'cpu',
        num_points=1024
    )
    
    test_loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )

    batch = next(iter(test_loader))

    X, X_normal = batch["src_points"], batch["src_points_normal"]  # [B, N, 3]
    Y, Y_normal = batch["model_points"], batch["model_points_normal"]  # [B, M, 3]

    X = X.to(device)
    X_normal = X_normal.to(device)
    Y = Y.to(device)
    Y_normal = Y_normal.to(device)

    H_t = torch.eye(4)[None].expand(1, -1, -1).to(device)

    for t in range(opts.n_diff_steps, 1, -1):  # [T, T-1, ..., 1]
        X_t = (H_t[:, :3, :3] @ X.transpose(2, 1) + H_t[:, :3, [3]]).transpose(2, 1)  # [B, N, 3]
        X_normal_t = (H_t[:, :3, :3] @ X_normal.transpose(2, 1)).transpose(2, 1)  # [B, N, 3]
        Rs_pred, ts_pred = surrogate_model.forward({
            "src_pcd": X_t,
            "src_pcd_normal": X_normal_t,
            "model_pcd": Y,
            "model_pcd_normal": Y_normal
        })
        _delta_H_t = torch.cat([Rs_pred, ts_pred.unsqueeze(-1)], dim=2)  # [B, 3, 4]
        delta_H_t = torch.eye(4)[None].expand(1, -1, -1).to(device)  # [B, 4, 4]
        delta_H_t[:, :3, :] = _delta_H_t
        H_0 = delta_H_t @ H_t

        gamma0 = opts.vs.gamma0[t]
        gamma1 = opts.vs.gamma1[t]
        H_t = se3_exp_map(gamma0 * se3_log_map(H_0) + gamma1 * se3_log_map(H_t))

        ### noise
        # if opts.is_add_noise:
        #     alpha_bar = opts.vs.alpha_bars[t]
        #     alpha_bar_ = opts.vs.alpha_bars[t-1]
        #     beta = opts.vs.betas[t]
        #     cc = ((1 - alpha_bar_) / (1.- alpha_bar)) * beta
        #     scale = torch.cat([torch.ones(3) * opts.sigma_r, torch.ones(3) * opts.sigma_t])[None].to(device)  # [1, 6]
        #     noise = torch.sqrt(cc) * scale * torch.randn(1, 6).to(device)  # [1, 6]
        #     H_noise = se3_exp_map(noise)
        #     H_t = H_noise @ H_t  #[1, 4, 4]

    Rs_pred = H_0[0, :3, :3]
    ts_pred = H_0[0, :3, 3]
    H_final_inv = torch.eye(4).to(device)
    H_final_inv[:3, :3] = Rs_pred.T
    H_final_inv[:3, 3] = -(Rs_pred.T @ ts_pred.unsqueeze(-1)).squeeze(-1)
    
    print("Ground truth pose: ")
    print(batch["pose"])

    print("Predicted pose:")
    print(H_final_inv)

    transformed_pcd_model = (H_final_inv[:3, :3] @ Y.transpose(2, 1) + H_final_inv[:3, [3]]).transpose(2, 1)

    #import ipdb; ipdb.set_trace()
    #dataset.visualize_sampled_cloud(transformed_pcd_model, f"{root_dir}/experiments/diffusion/eval/transformed_model_pcd.png")
    #dataset.visualize_sampled_cloud(X, f"{root_dir}/experiments/diffusion/eval/original_src_pcd.png")

    
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

    render_robot(
        renderer, H_final_inv.unsqueeze(0), batch['joint_angles_gt'],
        batch['img_size_render'], batch['fx_fy_render'],
        batch['cx_cy_render'], device,
        f'{root_dir}/experiments/diffusion/eval/multi_step_t{t}_pred.png'
    )

    render_robot(
        renderer, batch['pose'],
        batch['joint_angles_gt'],
        batch['img_size_render'], batch['fx_fy_render'], batch['cx_cy_render'],
        device,
        f"{root_dir}/experiments/diffusion/eval/render_gt.png",
    )


if __name__ == "__main__":
    run_inference()
