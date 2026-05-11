"""
Training script for SE(3) diffusion model on point cloud registration.
Mimics the official repo training procedure.
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torch.optim.lr_scheduler as lr_scheduler
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_dir)

from diffusion.diffusion_point_cloud.dcp import DCP, rigid_transform_3d, integrate_trans, transform
from se3_math import se3_log_map, se3_exp_map
from dataset_pointcloud_registration import PointCloudRegistrationDatasetSynthetic
from config import EvalConfig

from options import opts
from diffusion_scheduler import DiffusionScheduler


def compute_losses_diff(X, X_t, pred_transforms, gt_transform, loss_type="mae"):
    """
    Compute losses for diffusion process (noisy point clouds).
    
    Args:
        src_pcd: [B, N, 3] original source points
        src_pcd_t: [B, N, 3] noisy source points (after diffusion)
        pred_transforms: list of [B, 3, 4] predicted transforms
        transform_gt: [B, 3, 4] ground truth transform
        loss_type: "mae" or "mse"
    """
    R_gt, t_gt = gt_transform[:, :3, :3], gt_transform[:, :3, 3]
    inv_gt_transform = torch.cat([R_gt.transpose(1, 2), (-R_gt.transpose(1, 2) @ t_gt.unsqueeze(-1))], dim=2)
    pred_trans = pred_transforms[0]

    gt_src_transformed = (inv_gt_transform[:, :3, :3] @ X.permute(0, 2, 1) + inv_gt_transform[:, :3, 3:4]).permute(0, 2, 1)
    pred_src_transformed = (pred_trans[:, :3, :3] @ X_t.permute(0, 2, 1) + pred_trans[:, :3, 3:4]).permute(0, 2, 1)

    if loss_type == "mae":
        loss = torch.mean(torch.abs(pred_src_transformed - gt_src_transformed))
    elif loss_type == "mse":
        loss = torch.mean((pred_src_transformed - gt_src_transformed) ** 2)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    return {'total': loss, 'losses': [loss]}


def compute_losses_original(src_pcd, pred_transforms, transform_gt, loss_type="mae"):
    """
    Compute losses on original (non-diffused) point clouds.
    
    Args:
        src_pcd: [B, N, 3] source points
        pred_transforms: list of [B, 3, 4] predicted transforms
        transform_gt: [B, 3, 4] ground truth transform
        loss_type: "mae" or "mse"
    """
    src_pcd_transformed = (transform_gt[:, :3, :3] @ src_pcd.permute(0, 2, 1) + 
                          transform_gt[:, :3, 3:4]).permute(0, 2, 1)
    
    losses = []
    for pred_trans in pred_transforms:
        pred_src = (pred_trans[:, :3, :3] @ src_pcd.permute(0, 2, 1) + 
                   pred_trans[:, :3, 3:4]).permute(0, 2, 1)
        
        if loss_type == "mae":
            loss = torch.mean(torch.abs(pred_src - src_pcd_transformed))
        elif loss_type == "mse":
            loss = torch.mean((pred_src - src_pcd_transformed) ** 2)
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
        losses.append(loss)
    
    total_loss = sum(losses) / len(losses)
    return {'total': total_loss, 'losses': losses}


def train():
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    # diffusion configuration
    opts.n_diff_steps = 200
    opts.beta_1 = 1e-4
    opts.beta_T = 0.05
    opts.sigma_r = 0.05
    opts.sigma_t = 0.03
    
    opts.schedule_type = 'cosine'
    
    opts.vs = DiffusionScheduler(opts)
    surrogate_model = DCP(opts)
    
    #if torch.cuda.device_count() > 1:
    #    surrogate_model = torch.nn.DataParallel(surrogate_model, [0, 1])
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
    train_dataset = PointCloudRegistrationDatasetSynthetic(
        '/home/dbabic/synth_dataset/',
        'panda_synth_train_dr',
        'panda',
        eval_cfg,
        'cpu',
        num_points=1024,
    )

    #train_dataset = Subset(train_dataset, torch.randperm(len(train_dataset))[:100]) 
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    
    optimizer = torch.optim.Adam(surrogate_model.parameters(), lr=opts.lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=6, gamma=0.8)

    train_losses = []
    
    # Create eval directory if it doesn't exist
    eval_dir = os.path.join(root_dir, 'experiments/diffusion/eval')
    os.makedirs(eval_dir, exist_ok=True)

    learning_rates = []
    for epoch in range(opts.n_epochs):
        surrogate_model.train()
        
        running_train_loss = 0.0
        num_train_batches = 0

        for i, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch + 1}/{opts.n_epochs}")):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

            X, X_normal = batch["src_points"], batch["src_points_normal"]  # [B, N, 3]
            Y, Y_normal = batch["model_points"], batch["model_points_normal"]  # [B, M, 3]

            # extracted pose is pose of the robot in the camera frame
            Rs_gt, ts_gt = batch['pose'][:, :3, :3], batch["pose"][:, :3, 3]
            Rs_gt = Rs_gt.transpose(1, 2) 
            ts_gt = -(Rs_gt @ ts_gt.unsqueeze(-1)).squeeze(-1)

            B = batch['pose'].shape[0]

            H_0 = torch.eye(4)[None].expand(B, -1, -1).to(device) # ground truth pose
            H_0[:, :3, :3], H_0[:, :3, 3] = Rs_gt, ts_gt
            H_T = torch.eye(4)[None].expand(B, -1, -1).to(device) # identity pose

            taus = opts.vs.uniform_sample_t(B)
            alpha_bars = opts.vs.alpha_bars[taus].to(device)[:, None]  
            
            H_t = se3_exp_map((1. - torch.sqrt(alpha_bars)) * se3_log_map(H_T @ torch.inverse(H_0))) @ H_0 # interpolation

            # add noise
            scale = torch.cat([torch.ones(3) * opts.sigma_r, torch.ones(3) * opts.sigma_t])[None].to(device)  # [1, 6]
            noise = torch.sqrt(1. - alpha_bars) * scale * torch.randn(B, 6).to(device)  # [B, 6]
            H_noise = se3_exp_map(noise)
            H_t_noise = H_noise @ H_t

            # extract R and t from noisy transformation
            T_t_R = H_t_noise[:, :3, :3]  # [B, 3, 3]
            T_t_t = H_t_noise[:, :3, 3]  # [B, 3]

            # transform source points and normals with noisy transformation
            X_t = (T_t_R @ X.transpose(2, 1) + T_t_t.unsqueeze(-1)).transpose(2, 1)  # [B, N, 3]
            X_normal_t = (T_t_R @ X_normal.transpose(2, 1)).transpose(2, 1)

            input = {
                "src_pcd": X_t,
                "src_pcd_normal": X_normal_t,
                "model_pcd": Y,
                "model_pcd_normal": Y_normal,
            }
            Rs_pred_rot, ts_pred_rot = surrogate_model.forward(input) # map from noisy source to model
            pred_transforms = torch.cat([Rs_pred_rot, ts_pred_rot.unsqueeze(-1)], dim=2)  # [B, 3, 4]
            train_losses_diff = compute_losses_diff(X, X_t, [pred_transforms], batch['pose'], loss_type="mae")
            loss = train_losses_diff['total']
            running_train_loss += loss.item()

            # original losss
            # input = {
            #     "src_pcd": X,
            #     "src_pcd_normal": X_normal,
            #     "model_pcd": Y,
            #     "model_pcd_normal": Y_normal,
            # }
            # Rs_pred_rot1, ts_pred_rot1 = surrogate_model.forward(input) 
            # pred_transforms1 = torch.cat([Rs_pred_rot1, ts_pred_rot1.unsqueeze(-1)], dim=2)  # [B, 3, 4]
            # train_losses_origin = compute_losses_original(X, [pred_transforms1], batch['pose'], loss_type="mae")
            # loss = loss + train_losses_origin["total"]
            # running_train_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            num_train_batches += 1

        avg_train_loss = running_train_loss / num_train_batches
        train_losses.append(avg_train_loss)
        
        print(f"\nEpoch {epoch + 1}/{opts.n_epochs} - Avg Loss: {avg_train_loss:.6f}")
        learning_rates.append(optimizer.param_groups[0]['lr'])

        # Plot and save loss curve after each epoch
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(train_losses) + 1), train_losses, 'b-o', linewidth=2, markersize=6)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Average Loss', fontsize=12)
        plt.title('Training Loss over Epochs', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_path = os.path.join(root_dir, 'experiments/diffusion/eval/loss_curve_3.png')
        plt.savefig(plot_path, dpi=100)
        plt.close()

        # plt.figure(figsize=(10, 6))
        # plt.plot(range(1, len(learning_rates) + 1), learning_rates, 'r-o', linewidth=2, markersize=6)
        # plt.xlabel('Epoch', fontsize=12)
        # plt.ylabel('Learning Rate', fontsize=12)
        # plt.title('Learning Rate Schedule', fontsize=14)
        # plt.grid(True, alpha=0.3)
        # plt.tight_layout()
        # plot_path = os.path.join(root_dir, 'experiments/diffusion/eval/lr_schedule_1.png')
        # plt.savefig(plot_path, dpi=100)
        # plt.close()

        torch.save(surrogate_model.state_dict(), os.path.join(root_dir, f'experiments/diffusion/models_point_clouds_3/model_epoch_{epoch + 1}.pth'))
        scheduler.step()


if __name__ == '__main__':
    train()
