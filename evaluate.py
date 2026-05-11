import os
import sys
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import time
from scipy.ndimage import zoom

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
from PIL import Image

from networks.segmentation import RobotSegNet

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


# ============================================================================
# HELPER FUNCTIONS FOR METRIC COMPUTATION
# ============================================================================

# def compute_rotation_error(R_pred, R_gt):
#     """Compute rotation error in degrees.
    
#     Formula: angle = arccos((trace(R_pred^T @ R_gt) - 1) / 2)
#     This is the geodesic distance on SO(3).
#     """
#     if R_pred.dim() == 2:
#         R_pred = R_pred.unsqueeze(0)
#     if R_gt.dim() == 2:
#         R_gt = R_gt.unsqueeze(0)
    
#     if R_pred.shape[0] > 1:
#         # Batch case
#         trace = torch.diagonal(torch.bmm(R_pred.transpose(1, 2), R_gt), dim1=1, dim2=2).sum(dim=1)
#     else:
#         trace = torch.trace(R_pred[0].T @ R_gt[0])
#         trace = trace.unsqueeze(0)
    
#     # Clamp to avoid numerical issues with arccos
#     trace = torch.clamp((trace - 1) / 2, -1, 1)
#     angle = torch.acos(trace)
#     return torch.rad2deg(angle)

def compute_rotation_error(R_pred, R_gt):
    """Corrected Rotation error computation."""
    if R_pred.dim() == 2:
        R_pred = R_pred.unsqueeze(0)
    if R_gt.dim() == 2:
        R_gt = R_gt.unsqueeze(0)
    
    # R_err = R_pred^T @ R_gt
    R_err = torch.bmm(R_pred.transpose(1, 2), R_gt)
    
    # Trace of R_err
    trace = torch.diagonal(R_err, dim1=1, dim2=2).sum(dim=1)
    
    # CORRECT FORMULA: (trace - 1) / 2
    # The previous code used trace / 2, which caused the 0.00 error.
    clamped_trace = torch.clamp((trace - 1.0) / 2.0, -1.0, 1.0)
    angle = torch.acos(clamped_trace)
    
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



def visualize_iterative_registration(steps_history, output_dir):
    """
    Visualizes iterative point cloud registration across diffusion steps.
    
    Args:
        steps_history: list of dicts containing:
            - 'X_t': transformed source points at step t [1, N, 3]
            - 'Y': model points [1, M, 3]
            - 't': step number
        output_dir: directory to save visualization
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Select key steps to visualize (beginning, middle, end)
    #if len(steps_history) > 3:
    #    steps_to_viz = [0, len(steps_history)//2, -1]
    #else:
    #    steps_to_viz = list(range(len(steps_history)))
    steps_to_viz = [0, 1, 2, 3, 4]
    
    fig = plt.figure(figsize=(16, 4))
    
    for idx, step_idx in enumerate(steps_to_viz):
        ax = fig.add_subplot(1, len(steps_to_viz), idx+1, projection='3d')
        
        step_data = steps_history[step_idx]
        X_t = step_data['X_t'].squeeze(0).detach().cpu().numpy()  # [N, 3]
        Y = step_data['Y'].squeeze(0).detach().cpu().numpy()      # [M, 3]
        t = step_data['t']
        
        # Plot source cloud (blue)
        ax.scatter(X_t[:, 0], X_t[:, 1], X_t[:, 2], c='blue', s=10, 
                   alpha=0.6, label='Measured cloud')
        
        # Plot model cloud (red)
        ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c='red', s=10, 
                   alpha=0.6, label='Model cloud')
        
        # Set labels and title
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(f'Step t={t}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8)
        
        # Set equal aspect ratio
        max_range = np.array([X_t[:, 0].max()-X_t[:, 0].min(),
                              X_t[:, 1].max()-X_t[:, 1].min(),
                              X_t[:, 2].max()-X_t[:, 2].min()]).max() / 2.0
        mid_x = (X_t[:, 0].max()+X_t[:, 0].min()) * 0.5
        mid_y = (X_t[:, 1].max()+X_t[:, 1].min()) * 0.5
        mid_z = (X_t[:, 2].max()+X_t[:, 2].min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'iterative_registration.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved iterative registration visualization to {output_path}")


def visualize_pose_comparison(H_pred, H_gt, batch, renderer, device, output_dir):
    """
    Side-by-side visualization of ground truth and predicted robot poses.
    
    Args:
        H_pred: predicted transformation [4, 4]
        H_gt: ground truth transformation [4, 4]
        batch: batch data containing joint_angles, img_size_render, etc.
        renderer: PandaMeshRenderer instance
        device: torch device
        output_dir: directory to save visualization
    """
    os.makedirs(output_dir, exist_ok=True)
    
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        gt_path = os.path.join(tmpdir, 'gt.png')
        pred_path = os.path.join(tmpdir, 'pred.png')

        render_robot(
            renderer, H_gt.unsqueeze(0) if H_gt.dim() == 2 else H_gt,
            batch['joint_angles_gt'].unsqueeze(0),
            batch['img_size_render'].unsqueeze(0), batch['fx_fy_render'].unsqueeze(0),
            batch['cx_cy_render'].unsqueeze(0), device, gt_path
        )
        
        render_robot(
            renderer, H_pred.unsqueeze(0) if H_pred.dim() == 2 else H_pred,
            batch['joint_angles_gt'].unsqueeze(0),
            batch['img_size_render'].unsqueeze(0), batch['fx_fy_render'].unsqueeze(0),
            batch['cx_cy_render'].unsqueeze(0), device, pred_path
        )
        
        # Load and display images
        gt_img = plt.imread(gt_path)
        pred_img = plt.imread(pred_path)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].imshow(gt_img)
        axes[0].set_title('Ground Truth Pose', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(pred_img)
        axes[1].set_title('Predicted Pose', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        plt.tight_layout()
        output_path = os.path.join(output_dir, 'pose_comparison.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved pose comparison to {output_path}")


def run_inference(dataset_name='panda-3cam_realsense', num_visualization_samples=5):
    """
    Run inference on sample examples with visualization.
    
    Args:
        dataset_name: dataset to sample from
        num_visualization_samples: number of pose comparison examples to generate
    """
    
    # Setup diffusion model
    opts.is_test = True
    opts.is_save_res = True
    opts.n_diff_steps = 5
    opts.beta_1 = 0.2
    opts.beta_T = 0.8
    opts.sigma_r = 0.1
    opts.sigma_t = 0.01
    opts.schedule_type = 'cosine'
    
    opts.vs = DiffusionScheduler(opts)
    surrogate_model = DCP(opts)
    surrogate_model.load_state_dict(
        torch.load(f'{root_dir}/experiments/diffusion/models_point_clouds_3/model_epoch_15.pth')
    )
    surrogate_model = surrogate_model.to(device)
    surrogate_model.eval()
    
    # Setup evaluation config
    eval_cfg = EvalConfig()
    eval_cfg.robot = 'panda'
    eval_cfg.urdf_path = urdf_path
    eval_cfg.ee_name = "panda_hand"
    eval_cfg.mesh_files = [
        mesh_base_dir + f"/link{i}/link{i}.obj" for i in range(8)
    ] + [mesh_base_dir + "/hand/hand.obj"]
    
    # Load dataset
    print(f"\nLoading dataset: {dataset_name}")
    dataset = PointCloudRegistrationDatasetReal(
        '/home/dbabic/dataset/real/',
        dataset_name,
        'panda',
        eval_cfg,
        'cpu',
        num_points=1024
    )
    
    # Create output directory
    vis_output_dir = os.path.join(root_dir, 'experiments/diffusion/visualization')
    os.makedirs(vis_output_dir, exist_ok=True)
    
    print(f"\nGenerating visualizations for {num_visualization_samples} samples...\n")
    indices = torch.randperm(len(dataset))[:num_visualization_samples]
    
    with torch.no_grad():
        for sample_idx in indices:
            batch = dataset[sample_idx]
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            
            X, X_normal = batch["src_points"], batch["src_points_normal"]
            Y, Y_normal = batch["model_points"], batch["model_points_normal"]
            
            # Add batch dimension
            X = X.unsqueeze(0)
            X_normal = X_normal.unsqueeze(0)
            Y = Y.unsqueeze(0)
            Y_normal = Y_normal.unsqueeze(0)
            
            # Initialize transformation at identity
            H_t = torch.eye(4)[None].expand(1, -1, -1).to(device)
            steps_history = []
            
            print(f"Processing sample {sample_idx}...")
            
            # Backward diffusion process - store all steps
            for t in range(opts.n_diff_steps, 1, -1):
                X_t = (H_t[:, :3, :3] @ X.transpose(2, 1) + H_t[:, :3, [3]]).transpose(2, 1)
                X_normal_t = (H_t[:, :3, :3] @ X_normal.transpose(2, 1)).transpose(2, 1)
                
                # Store step for visualization (all steps this time)
                steps_history.append({
                    'X_t': X_t.clone(),
                    'Y': Y.clone(),
                    't': t
                })
                
                # Network prediction
                Rs_pred, ts_pred = surrogate_model.forward({
                    "src_pcd": X_t,
                    "src_pcd_normal": X_normal_t,
                    "model_pcd": Y,
                    "model_pcd_normal": Y_normal
                })
                
                _delta_H_t = torch.cat([Rs_pred, ts_pred.unsqueeze(-1)], dim=2)
                delta_H_t = torch.eye(4)[None].expand(1, -1, -1).to(device)
                delta_H_t[:, :3, :] = _delta_H_t
                H_0 = delta_H_t @ H_t
                
                gamma0 = opts.vs.gamma0[t]
                gamma1 = opts.vs.gamma1[t]
                H_t = se3_exp_map(gamma0 * se3_log_map(H_0) + gamma1 * se3_log_map(H_t))

            H_t = H_0
            X_t = (H_t[:, :3, :3] @ X.transpose(2, 1) + H_t[:, :3, [3]]).transpose(2, 1)
            X_normal_t = (H_t[:, :3, :3] @ X_normal.transpose(2, 1)).transpose(2, 1)
            
            # Store step for visualization (all steps this time)
            steps_history.append({
                'X_t': X_t.clone(),
                'Y': Y.clone(),
                't': t-1
            })
            
            # Compute final pose (inverse transformation)
            Rs_pred = H_0[0, :3, :3]
            ts_pred = H_0[0, :3, 3]
            H_pred = torch.eye(4).to(device)
            H_pred[:3, :3] = Rs_pred.T
            H_pred[:3, 3] = -(Rs_pred.T @ ts_pred.unsqueeze(-1)).squeeze(-1)
            
            # Ground truth pose
            H_gt = batch['pose']
            
            # Create sample directory
            sample_dir = os.path.join(vis_output_dir, f'sample_{sample_idx:03d}')
            os.makedirs(sample_dir, exist_ok=True)
            
            # Save iterative registration visualization (with all steps)
            #import ipdb; ipdb.set_trace()
            visualize_iterative_registration(steps_history, sample_dir)
            
            # Save pose comparison
            visualize_pose_comparison(H_pred, H_gt, batch, renderer, device, sample_dir)
            
            print(f"  ✓ Saved visualizations to {sample_dir}")
    
    print(f"\n{'='*60}")
    print(f"Visualization complete!")
    print(f"Results saved to: {vis_output_dir}")
    print(f"{'='*60}\n")


def evaluate_on_dataset(dataset_name, num_samples=None):
    """
    Evaluate the model on a real dataset and compute metrics.
    
    Args:
        dataset_name: one of ['panda-3cam_kinect360', 'panda-3cam_azure', 'panda-3cam_realsense']
        num_samples: number of samples to evaluate on (None = use all samples)
    """
    # Run verification once at the start
    verify_metrics()
    
    # Setup diffusion model
    opts.is_test = True
    opts.is_save_res = True
    opts.n_diff_steps = 5
    opts.beta_1 = 0.2
    opts.beta_T = 0.8
    opts.sigma_r = 0.1
    opts.sigma_t = 0.01
    opts.schedule_type = 'cosine'
    
    opts.vs = DiffusionScheduler(opts)
    surrogate_model = DCP(opts)
    surrogate_model.load_state_dict(
        torch.load(f'{root_dir}/experiments/diffusion/models_point_clouds_3/model_epoch_15.pth')
    )
    surrogate_model = surrogate_model.to(device)
    surrogate_model.eval()
    
    # Setup evaluation config
    eval_cfg = EvalConfig()
    eval_cfg.robot = 'panda'
    eval_cfg.urdf_path = urdf_path
    eval_cfg.ee_name = "panda_hand"
    eval_cfg.mesh_files = [
        mesh_base_dir + f"/link{i}/link{i}.obj" for i in range(8)
    ] + [mesh_base_dir + "/hand/hand.obj"]
    
    # Load dataset
    print(f"\nLoading dataset: {dataset_name}")
    dataset = PointCloudRegistrationDatasetReal(
        '/home/dbabic/dataset/real/',
        dataset_name,
        'panda',
        eval_cfg,
        'cpu',
        num_points=1024
    )
    
    # Limit number of samples if specified
    if num_samples is not None:
        subset_indices = torch.randperm(len(dataset))[:min(num_samples, len(dataset))]
        dataset_subset = Subset(dataset, subset_indices)
    else:
        dataset_subset = dataset
    
    test_loader = DataLoader(
        dataset_subset,
        batch_size=1,
        shuffle=False,
        drop_last=False,
    )
    
    # Metrics storage
    rotation_errors = []
    translation_errors = []
    chamfer_distances = []
    add_errors = []
    inference_times = []
    
    # Create output directory
    eval_output_dir = os.path.join(
        root_dir, 
        f'experiments/diffusion/eval/{dataset_name}'
    )
    os.makedirs(eval_output_dir, exist_ok=True)
    
    print(f"Evaluating on {len(dataset_subset)} samples...\n")
    
    with torch.no_grad():
        for idx, batch in enumerate(tqdm(test_loader, desc=f"Evaluating {dataset_name}")):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            
            X, X_normal = batch["src_points"], batch["src_points_normal"]
            Y, Y_normal = batch["model_points"], batch["model_points_normal"]
            
            # Start timing inference
            inference_start = time.time()
            
            # Initialize transformation at identity
            H_t = torch.eye(4)[None].expand(1, -1, -1).to(device)
            steps_history = []
            
            # Backward diffusion process
            for t in range(opts.n_diff_steps, 1, -1):
                X_t = (H_t[:, :3, :3] @ X.transpose(2, 1) + H_t[:, :3, [3]]).transpose(2, 1)
                X_normal_t = (H_t[:, :3, :3] @ X_normal.transpose(2, 1)).transpose(2, 1)
                
                # Store step for visualization (only for first few samples)
                if idx < 3:
                    steps_history.append({
                        'X_t': X_t.clone(),
                        'Y': Y.clone(),
                        't': t
                    })
                
                # Network prediction
                Rs_pred, ts_pred = surrogate_model.forward({
                    "src_pcd": X_t,
                    "src_pcd_normal": X_normal_t,
                    "model_pcd": Y,
                    "model_pcd_normal": Y_normal
                })
                
                _delta_H_t = torch.cat([Rs_pred, ts_pred.unsqueeze(-1)], dim=2)
                delta_H_t = torch.eye(4)[None].expand(1, -1, -1).to(device)
                delta_H_t[:, :3, :] = _delta_H_t
                H_0 = delta_H_t @ H_t
                
                gamma0 = opts.vs.gamma0[t]
                gamma1 = opts.vs.gamma1[t]
                H_t = se3_exp_map(gamma0 * se3_log_map(H_0) + gamma1 * se3_log_map(H_t))
            
            # Compute final pose (inverse transformation)
            Rs_pred = H_0[0, :3, :3]
            ts_pred = H_0[0, :3, 3]
            H_pred = torch.eye(4).to(device)
            H_pred[:3, :3] = Rs_pred.T
            H_pred[:3, 3] = -(Rs_pred.T @ ts_pred.unsqueeze(-1)).squeeze(-1)
            
            # Ground truth pose
            H_gt = batch['pose'][0].to(device)  # Shape: [4, 4]
            
            # Compute metrics
            R_gt = H_gt[:3, :3]
            t_gt = H_gt[:3, 3]
            
            rot_error = compute_rotation_error(H_pred[:3, :3], R_gt)
            trans_error = compute_translation_error(H_pred[:3, 3], t_gt)
        
            # Transformed source points
            src_transformed = (H_pred[:3, :3] @ X.squeeze(0).T + H_pred[:3, 3:4]).T.unsqueeze(0)
            chamfer_error = compute_point_cloud_error(src_transformed, Y)
            
            # Transform robot keypoints to camera frame using predicted and ground truth poses
            # According to paper's ADD metric (Eq. 11):
            # ADD = (1/n) * Σ ||c_bT_pred * p_i - c_bT_gt * p_i||
            # 
            # Since configuration is fixed (ground truth), the keypoints Y are identical
            # for both predictions. Only the pose transformation differs.
            model_points_pred = (H_pred[:3, :3] @ Y.squeeze(0).T + H_pred[:3, 3:4]).T.unsqueeze(0)
            model_points_gt = (H_gt[:3, :3] @ Y.squeeze(0).T + H_gt[:3, 3:4]).T.unsqueeze(0)
            add_error = compute_add_error(model_points_pred, model_points_gt)
            
            inference_time = time.time() - inference_start
            
            rotation_errors.append(rot_error.item())
            translation_errors.append(trans_error.item())
            chamfer_distances.append(chamfer_error.item())
            add_errors.append(add_error.item())
            inference_times.append(inference_time)
            
            # Save visualizations for first few samples
            # if idx < 3:
            #     sample_dir = os.path.join(eval_output_dir, f'sample_{idx:03d}')
            #     os.makedirs(sample_dir, exist_ok=True)
                
            #     # Save iterative registration visualization
            #     visualize_iterative_registration(steps_history, sample_dir)
                
            #     # Save pose comparison
            #     visualize_pose_comparison(H_pred, H_gt, batch, renderer, device, sample_dir)
    
    # Compute AUC
    auc_value = compute_auc(add_errors, threshold=0.1)
    
    # Compute and print statistics
    rotation_errors = np.array(rotation_errors)
    translation_errors = np.array(translation_errors)
    chamfer_distances = np.array(chamfer_distances)
    add_errors = np.array(add_errors)
    inference_times = np.array(inference_times)
    
    print(f"\n{'='*60}")
    print(f"Evaluation Results for {dataset_name}")
    print(f"{'='*60}")
    print(f"Rotation Error (degrees):")
    print(f"  Mean: {rotation_errors.mean():.2f}°")
    print(f"  Median: {np.median(rotation_errors):.2f}°")
    print(f"  Std: {rotation_errors.std():.2f}°")
    print(f"\nTranslation Error (mm):")
    print(f"  Mean: {translation_errors.mean():.2f} mm")
    print(f"  Median: {np.median(translation_errors):.2f} mm")
    print(f"  Std: {translation_errors.std():.2f} mm")
    print(f"\nChamfer Distance (mm):")
    print(f"  Mean: {chamfer_distances.mean():.2f} mm")
    print(f"  Median: {np.median(chamfer_distances):.2f} mm")
    print(f"  Std: {chamfer_distances.std():.2f} mm")
    print(f"\nADD Error (mm):")
    print(f"  Mean: {add_errors.mean():.2f} mm")
    print(f"  Median: {np.median(add_errors):.2f} mm")
    print(f"  Std: {add_errors.std():.2f} mm")
    print(f"  AUC (0.1m threshold): {auc_value:.3f}%")
    print(f"\nInference Time (per sample):")
    print(f"  Mean: {inference_times.mean():.4f} s ({inference_times.mean()*1000:.2f} ms)")
    print(f"  Median: {np.median(inference_times):.4f} s ({np.median(inference_times)*1000:.2f} ms)")
    print(f"  Std: {inference_times.std():.4f} s ({inference_times.std()*1000:.2f} ms)")
    print(f"  Min: {inference_times.min():.4f} s ({inference_times.min()*1000:.2f} ms)")
    print(f"  Max: {inference_times.max():.4f} s ({inference_times.max()*1000:.2f} ms)")
    print(f"{'='*60}\n")
    
    # Save results to JSON
    results = {
        'dataset': dataset_name,
        'num_samples': len(dataset_subset),
        'rotation_error_deg': {
            'mean': float(rotation_errors.mean()),
            'median': float(np.median(rotation_errors)),
            'std': float(rotation_errors.std()),
        },
        'translation_error_mm': {
            'mean': float(translation_errors.mean()),
            'median': float(np.median(translation_errors)),
            'std': float(translation_errors.std()),
        },
        'chamfer_distance_mm': {
            'mean': float(chamfer_distances.mean()),
            'median': float(np.median(chamfer_distances)),
            'std': float(chamfer_distances.std()),
        },
        'add_error_mm': {
            'mean': float(add_errors.mean()),
            'median': float(np.median(add_errors)),
            'std': float(add_errors.std()),
        },
        'auc_0_1m': float(auc_value),
        'inference_time_sec': {
            'mean': float(inference_times.mean()),
            'median': float(np.median(inference_times)),
            'std': float(inference_times.std()),
            'min': float(inference_times.min()),
            'max': float(inference_times.max()),
        },
    }
    
    results_path = os.path.join(eval_output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {results_path}")
    
    return results


def evaluate_all_datasets(num_samples_per_dataset=100):
    """
    Evaluate the model on all three real datasets:
    - panda-3cam_kinect360
    - panda-3cam_azure
    - panda-3cam_realsense
    
    Args:
        num_samples_per_dataset: number of samples per dataset
    """
    datasets = ['panda-3cam_kinect360', 'panda-3cam_azure', 'panda-3cam_realsense']
    all_results = {}
    
    for dataset_name in datasets:
        try:
            results = evaluate_on_dataset(dataset_name, num_samples_per_dataset)
            all_results[dataset_name] = results
        except Exception as e:
            print(f"Error evaluating {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save summary
    summary_path = os.path.join(root_dir, 'experiments/diffusion/eval/summary_all_datasets.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=4)
    print(f"\nSummary saved to {summary_path}")
    
    return all_results


def verify_metrics():
    """
    Sanity check: verify rotation, translation, and ADD error computations
    with known test cases.
    
    All metrics follow the paper's definitions:
    - Rotation Error: geodesic distance on SO(3) in degrees
    - Translation Error: Euclidean distance in mm
    - ADD: Average Euclidean distance of model points in camera frame (Eq. 11 in paper)
    """
    print("\n" + "="*60)
    print("METRIC VERIFICATION TEST")
    print("="*60)
    
    # Test 1: Identity rotations should have 0 error
    R_identity = torch.eye(3).unsqueeze(0)
    rot_error = compute_rotation_error(R_identity, R_identity)
    print(f"\n✓ Identity rotation error: {rot_error.item():.6f}° (should be ~0)")
    assert rot_error.item() < 0.01, "Identity rotation should have near-zero error"
    
    # Test 2: 90-degree rotation around Z axis
    R_90z = torch.tensor([[[0, -1, 0], [1, 0, 0], [0, 0, 1]]], dtype=torch.float32)
    rot_error_90 = compute_rotation_error(R_90z, torch.eye(3).unsqueeze(0))
    print(f"✓ 90° rotation error: {rot_error_90.item():.2f}° (should be ~90)")
    assert 89 < rot_error_90.item() < 91, f"90° rotation should give ~90°, got {rot_error_90.item()}"
    
    # Test 3: Translation error (1 meter in X direction)
    t_pred = torch.tensor([[1.0, 0.0, 0.0]])  # 1m in X
    t_gt = torch.tensor([[0.0, 0.0, 0.0]])
    trans_error = compute_translation_error(t_pred, t_gt)
    print(f"✓ Translation error (1m away): {trans_error.item():.2f} mm (should be ~1000 mm)")
    assert 999 < trans_error.item() < 1001, "1m translation should give ~1000 mm"
    
    print("="*60)
    print("All verification tests passed! ✓")
    print("="*60 + "\n")


def compute_add_error(pred_model_points, gt_model_points):
    """
    Compute Average Distance of Model (ADD) metric as per paper (Eq. 11):
    
    ADD = (1/n) * Σ ||c_bT_pred * p_i - c_bT_gt * p_i||
    
    Where:
    - c_bT_pred, c_bT_gt are the predicted and ground-truth camera-to-robot poses
    - p_i are the 3D robot keypoints in robot frame (from ground truth configuration)
    
    Since configuration is fixed (ground truth), the keypoint set p_i is identical
    for both predicted and ground truth transformations. Only the pose varies.
    
    Args:
        pred_model_points: [B, N, 3] keypoints in camera frame using predicted pose
        gt_model_points: [B, N, 3] keypoints in camera frame using ground truth pose
    
    Returns:
        ADD error in mm
    """
    # Compute Euclidean distance for each keypoint in camera frame
    distances = torch.norm(pred_model_points - gt_model_points, dim=2)  # [B, N]
    
    # Average over all keypoints: ADD = (1/n) * Σ distances
    add = distances.mean(dim=1) * 1000  # Convert to mm
    return add


def compute_auc(add_distances, threshold=0.1):
    """
    Compute Area Under Curve (AUC) for ADD metric.
    
    Args:
        add_distances: list or array of ADD distances in mm
        threshold: maximum distance threshold in meters (default 0.1m = 100mm)
    
    Returns:
        AUC value as percentage (0-100)
    """
    add_distances = np.array(add_distances) / 1000.0  # Convert mm to m
    num_thresholds = 100
    thresholds = np.linspace(0, threshold, num_thresholds)
    
    auc = 0.0
    for t in thresholds:
        # Percentage of samples below threshold
        correct = np.sum(add_distances <= t) / len(add_distances)
        auc += correct
    
    auc = auc / num_thresholds
    return auc * 100  # Return as percentage


def generate_latex_table(summary_path):
    """
    Generate LaTeX table in GISR paper format from evaluation results.
    
    Args:
        summary_path: path to summary_all_datasets.json
    
    Returns:
        LaTeX table string
    """
    with open(summary_path, 'r') as f:
        results = json.load(f)
    
    # Map dataset names to GISR format
    dataset_mapping = {
        'panda-3cam_azure': ('Panda-3Cam-AK', 'Azure Kinect'),
        'panda-3cam_kinect360': ('Panda-3Cam-XK', 'Kinect 360'),
        'panda-3cam_realsense': ('Panda-3Cam-RS', 'RealSense'),
    }
    
    # LaTeX table header in GISR format
    latex = """\\begin{table}[H]
    \\centering
    \\scriptsize
    \\begin{tabular}{|l|c|cc|cc|cc|c|c|}
    \\hline
    \\textbf{Method} & \\textbf{Θgt} & \\multicolumn{2}{c|}{\\textbf{Panda-3Cam-AK}} & \\multicolumn{2}{c|}{\\textbf{Panda-3Cam-XK}} & \\multicolumn{2}{c|}{\\textbf{Panda-3Cam-RS}} & \\textbf{ADD (m)} & \\textbf{Time (s)} \\\\
    \\cline{3-8}
     &  & \\textbf{AUC} ↑ & \\textbf{ADD (m)} ↓ & \\textbf{AUC} ↑ & \\textbf{ADD (m)} ↓ & \\textbf{AUC} ↑ & \\textbf{ADD (m)} ↓ & \\textbf{all} ↓ & \\textbf{(mean)} ↓ \\\\
    \\hline
"""
    
    # Collect data for all datasets
    dataset_data = {}
    for dataset_name, dataset_results in sorted(results.items()):
        if isinstance(dataset_results, dict) and 'add_error_mm' in dataset_results:
            if dataset_name in dataset_mapping:
                gisr_name, _ = dataset_mapping[dataset_name]
                auc = dataset_results['auc_0_1m'] / 100.0  # Convert from percentage to 0-1 scale
                add_mean = dataset_results['add_error_mm']['mean'] / 1000.0  # Convert to meters
                dataset_data[gisr_name] = {
                    'auc': auc,
                    'add': add_mean
                }
    
    # Calculate aggregate ADD (mean across all datasets)
    all_adds = [d['add'] for d in dataset_data.values()]
    aggregate_add = np.mean(all_adds) if all_adds else 0.0
    
    # Add SE(3) Diffusion row
    latex += "    SE(3) Diffusion & ✗"
    for gisr_name in ['Panda-3Cam-AK', 'Panda-3Cam-XK', 'Panda-3Cam-RS']:
        if gisr_name in dataset_data:
            auc = dataset_data[gisr_name]['auc']
            add = dataset_data[gisr_name]['add']
            latex += f" & {auc:.3f} & {add:.3f}"
        else:
            latex += " & - & -"
    latex += f" & {aggregate_add:.3f} & - \\\\\n"
    
    latex += "    \\hline\n    \\end{tabular}\n    \\caption{SE(3) Diffusion Model vs. GISR Methods on Real Panda-3Cam Datasets}\n    \\label{tab:gisr_comparison}\n    \\end{table}\n"
    
    return latex


def save_latex_table(latex_content, output_path):
    """
    Save LaTeX table to file.
    
    Args:
        latex_content: LaTeX table string
        output_path: path where to save the .tex file
    """
    with open(output_path, 'w') as f:
        f.write(latex_content)
    print(f"\nLaTeX table saved to {output_path}")


def generate_robot_point_clouds(num_samples=5, dataset_name='panda-3cam_kinect360'):
    """
    Generate robot point clouds using:
    1. Monocular depth estimation (MiDaS)
    2. Rendered robot mask from ground truth pose + URDF
    3. Overlay depth with robot mask to extract robot depth
    4. Convert depth + RGB + K to 3D point cloud
    
    Args:
        num_samples: number of samples to process
        dataset_name: which dataset to use
    """
    
    try:
        from transformers import pipeline
        from PIL import Image as PILImage
    except ImportError:
        print("Error: transformers library not installed")
        return
    
    # Load MiDaS model for monocular depth
    print("Loading MiDaS monocular depth model...")
    try:
        depth_pipeline = pipeline(task="depth-estimation", model="Intel/dpt-large")
        print("✓ MiDaS model loaded successfully")
    except Exception as e:
        print(f"Error loading MiDaS: {e}")
        return
    
    # Setup evaluation config
    eval_cfg = EvalConfig()
    eval_cfg.robot = 'panda'
    eval_cfg.urdf_path = urdf_path
    eval_cfg.ee_name = "panda_hand"
    eval_cfg.mesh_files = mesh_files
    
    # Load dataset
    print(f"Loading dataset: {dataset_name}")
    dataset = PointCloudRegistrationDatasetReal(
        '/home/dbabic/dataset/real/',
        dataset_name,
        'panda',
        eval_cfg,
        device,
        num_points=4096
    )
    
    # Initialize mesh renderer for mask rendering
    panda_robot = PandaRobotArm(urdf_path=eval_cfg.urdf_path, ee_name=eval_cfg.ee_name, device=device)
    mesh_renderer = PandaMeshRenderer(
        robot=panda_robot,
        mesh_files=eval_cfg.mesh_files,
        device=device,
        batch_size=1,
        image_size=(480, 640)
    )
    
    # Create output directory
    root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pc_output_dir = os.path.join(root_dir, 'experiments/diffusion/robot_point_clouds')
    os.makedirs(pc_output_dir, exist_ok=True)
    
    print(f"\nGenerating point clouds for {num_samples} samples...\n")
    indices = torch.randperm(len(dataset))[:min(num_samples, len(dataset))]
    
    for sample_idx, idx in enumerate(indices):
        batch = dataset[idx]
        data_id = batch['data_id']
        
        # Extract image
        img = batch['img']  # [C, H, W]
        img_display = img.permute(1, 2, 0).numpy()  # [H, W, C]
        
        # Ensure RGB
        if img_display.shape[2] == 1:
            img_display = np.repeat(img_display, 3, axis=2)
        
        # Convert to uint8
        img_uint8 = (img_display * 255).astype(np.uint8) if img_display.max() <= 1.0 else img_display.astype(np.uint8)
        img_h, img_w = img_uint8.shape[:2]
        
        print(f"  Sample {sample_idx} ({data_id}):")
        
        # ===== Step 1: Estimate monocular depth =====
        print(f"    Running MiDaS depth estimation...")
        pil_image = PILImage.fromarray(img_uint8)
        depth_result = depth_pipeline(pil_image)
        depth_map_raw = np.array(depth_result['depth']).astype(np.float32)  # May be different resolution
        
        # Resize depth map to match original image if needed
        if depth_map_raw.shape != (img_h, img_w):
            print(f"      Depth map resizing from {depth_map_raw.shape} to ({img_h}, {img_w})")
            scale_factors = (img_h / depth_map_raw.shape[0], img_w / depth_map_raw.shape[1])
            depth_map = zoom(depth_map_raw, scale_factors, order=1)
        else:
            depth_map = depth_map_raw
        
        # Normalize depth to roughly [0, 1] for visualization
        depth_min, depth_max = depth_map.min(), depth_map.max()
        depth_normalized = (depth_map - depth_min) / (depth_max - depth_min + 1e-6)
        
        print(f"      Depth range: {depth_min:.3f} - {depth_max:.3f} meters")
        print(f"      Depth shape: {depth_map.shape}")
        
        # ===== Step 2: Render robot mask from GT pose =====
        print(f"    Rendering robot mask from ground truth pose...")
        pose_gt = batch['pose']  # [3, 4]
        joint_angles = batch['joint_angles_gt'].unsqueeze(0)  # [1, 7]
        K_orig = batch['K_orig']  # [3, 3]
        
        # Create pose as [1, 3, 4]
        pose_batch = pose_gt.unsqueeze(0).to(device)  # [1, 3, 4]
        
        # Extract intrinsics correctly
        # K = [fx  0  cx]
        #     [ 0 fy  cy]
        #     [ 0  0   1]
        focal_length = torch.tensor([[K_orig[0, 0].item(), K_orig[1, 1].item()]], device=device)  # [1, 2] = [fx, fy]
        principal_point = torch.tensor([[K_orig[0, 2].item(), K_orig[1, 2].item()]], device=device)  # [1, 2] = [cx, cy]
        
        # Debug: check pose values
        print(f"      Pose shape: {pose_batch.shape}")
        print(f"      Joint angles shape: {joint_angles.shape}")
        print(f"      Focal length: {focal_length}")
        print(f"      Principal point: {principal_point}")
        print(f"      Image size: ({img_h}, {img_w})")

        robot_mask = render_robot(
            renderer, batch['pose'].unsqueeze(0), batch['joint_angles_gt'].unsqueeze(0), 
            batch['img_size_render'].unsqueeze(0), 
            batch['fx_fy_render'].unsqueeze(0), batch['cx_cy_render'].unsqueeze(0), device,
        ).float()
        
        robot_mask_np = robot_mask.squeeze().cpu().numpy().astype(bool)  # [H, W]
        
        # Make sure robot_mask_np is 2D
        if robot_mask_np.ndim == 0:
            robot_mask_np = np.zeros((img_h, img_w), dtype=bool)
        elif robot_mask_np.ndim == 1:
            robot_mask_np = np.zeros((img_h, img_w), dtype=bool)
        
        # Ensure shape matches depth_map
        if robot_mask_np.shape != depth_map.shape:
            print(f"      WARNING: Mask shape {robot_mask_np.shape} != depth shape {depth_map.shape}, resizing...")
            scale_y = depth_map.shape[0] / robot_mask_np.shape[0]
            scale_x = depth_map.shape[1] / robot_mask_np.shape[1]
            robot_mask_np = zoom(robot_mask_np.astype(float), (scale_y, scale_x), order=0) > 0.5
        
        print(f"      Robot mask: {robot_mask_np.sum():.0f} pixels ({100*robot_mask_np.sum()/(img_h*img_w):.1f}%)")
        
        # ===== Step 3: Extract robot depth =====
        print(f"    Extracting robot depth...")
        robot_depth = depth_map.copy()
        robot_depth[~robot_mask_np] = 0  # Zero out non-robot pixels
        
        # ===== Step 4: Convert depth to point cloud =====
        print(f"    Converting to point cloud...")
        # Create pixel coordinates
        xx, yy = np.meshgrid(np.arange(img_w), np.arange(img_h))
        
        # Unproject to 3D using camera intrinsics
        K = K_orig.cpu().numpy()
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        
        # Depth in meters (MiDaS gives relative depth, scale it)
        z = depth_map
        x = (xx - cx) * z / fx
        y = (yy - cy) * z / fy
        
        points_3d = np.stack([x, y, z], axis=-1)  # [H, W, 3]
        points_3d = points_3d[robot_mask_np]  # Extract only robot points
        
        print(f"      Generated point cloud: {points_3d.shape[0]} points")
        
        # ===== Step 5: Visualizations =====
        # Create comprehensive visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # Original RGB
        axes[0, 0].imshow(img_display)
        axes[0, 0].set_title('Original RGB', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        # Estimated depth
        im1 = axes[0, 1].imshow(depth_normalized, cmap='viridis')
        axes[0, 1].set_title('Monocular Depth (MiDaS)', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        plt.colorbar(im1, ax=axes[0, 1], label='Normalized Depth')
        
        # Robot mask
        axes[0, 2].imshow(robot_mask_np, cmap='gray')
        axes[0, 2].set_title(f'Rendered Robot Mask (GT Pose)', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        
        # Robot depth
        robot_depth_viz = depth_normalized.copy()
        robot_depth_viz[~robot_mask_np] = 0
        im2 = axes[1, 0].imshow(robot_depth_viz, cmap='hot')
        axes[1, 0].set_title('Robot Depth (Masked)', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        plt.colorbar(im2, ax=axes[1, 0], label='Normalized Depth')
        
        # Overlay: depth overlaid on RGB
        depth_3ch = np.stack([robot_depth_viz]*3, axis=2)
        blended = 0.5 * img_display + 0.5 * depth_3ch
        axes[1, 1].imshow(blended)
        axes[1, 1].set_title('Depth Overlay on RGB', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        
        # Point cloud statistics
        ax_stats = axes[1, 2]
        ax_stats.axis('off')
        stats_text = f"""Point Cloud Statistics
        
Total Points: {points_3d.shape[0]:,}
Dimensions: {points_3d.shape[1]}

X range: [{points_3d[:, 0].min():.3f}, {points_3d[:, 0].max():.3f}]
Y range: [{points_3d[:, 1].min():.3f}, {points_3d[:, 1].max():.3f}]
Z range: [{points_3d[:, 2].min():.3f}, {points_3d[:, 2].max():.3f}]

Robot mask coverage: {100*robot_mask_np.sum()/(img_h*img_w):.1f}%
Depth range: {depth_min:.3f} - {depth_max:.3f} m
        """
        ax_stats.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                     verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        # Save 2D visualization
        viz_path = os.path.join(pc_output_dir, f'pointcloud_sample_{sample_idx:03d}_{data_id}.png')
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # ===== Step 6: 3D Point Cloud Visualization =====
        print(f"    Creating 3D visualization...")
        fig = plt.figure(figsize=(16, 12))
        
        # Create 4 views of the same point cloud
        views = [
            (30, 45, '3D Point Cloud (Isometric)'),
            (0, 0, '3D Point Cloud (Front)'),
            (0, 90, '3D Point Cloud (Side)'),
            (90, 0, '3D Point Cloud (Top)'),
        ]
        
        for idx, (elev, azim, title) in enumerate(views):
            ax = fig.add_subplot(2, 2, idx + 1, projection='3d')
            
            # Color points by depth
            colors = plt.cm.viridis((depth_map[robot_mask_np] - depth_min) / (depth_max - depth_min + 1e-6))
            
            # Scatter plot
            scatter = ax.scatter(
                points_3d[:, 0],
                points_3d[:, 1],
                points_3d[:, 2],
                c=colors,
                s=2,
                alpha=0.6
            )
            
            ax.set_xlabel('X (m)', fontsize=10)
            ax.set_ylabel('Y (m)', fontsize=10)
            ax.set_zlabel('Z (m)', fontsize=10)
            ax.set_title(title, fontsize=11, fontweight='bold')
            
            # Set viewing angle
            ax.view_init(elev=elev, azim=azim)
            
            # Set equal aspect ratio for better visualization
            max_range = np.array([
                points_3d[:, 0].max() - points_3d[:, 0].min(),
                points_3d[:, 1].max() - points_3d[:, 1].min(),
                points_3d[:, 2].max() - points_3d[:, 2].min()
            ]).max() / 2.0
            mid_x = (points_3d[:, 0].max() + points_3d[:, 0].min()) * 0.5
            mid_y = (points_3d[:, 1].max() + points_3d[:, 1].min()) * 0.5
            mid_z = (points_3d[:, 2].max() + points_3d[:, 2].min()) * 0.5
            ax.set_xlim(mid_x - max_range, mid_x + max_range)
            ax.set_ylim(mid_y - max_range, mid_y + max_range)
            ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        plt.tight_layout()
        
        # Save 3D visualization
        viz_3d_path = os.path.join(pc_output_dir, f'pointcloud_3d_sample_{sample_idx:03d}_{data_id}.png')
        plt.savefig(viz_3d_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    ✓ Saved 3D visualization to {viz_3d_path}")
        
        # Save point cloud as numpy and PLY
        pc_path = os.path.join(pc_output_dir, f'robot_pc_{sample_idx:03d}_{data_id}.npy')
        np.save(pc_path, points_3d)
        
        # Also save as PLY for easy viewing
        try:
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points_3d)
            # Color points by depth for visualization
            colors = plt.cm.viridis((depth_map[robot_mask_np] - depth_min) / (depth_max - depth_min + 1e-6))[:, :3]
            pcd.colors = o3d.utility.Vector3dVector(colors)
            ply_path = pc_path.replace('.npy', '.ply')
            o3d.io.write_point_cloud(ply_path, pcd)
            print(f"    ✓ Saved point cloud (PLY) to {ply_path}")
        except ImportError:
            print(f"    (Open3D not available for PLY export)")
        
        print(f"    ✓ Saved 2D visualization to {viz_path}")
        print(f"    ✓ Saved point cloud (NumPy) to {pc_path}")
    
    print(f"\n{'='*60}")
    print(f"Point cloud generation complete!")
    print(f"Results saved to: {pc_output_dir}")
    print(f"{'='*60}\n")


def generate_robot_segmentation(num_samples=5, dataset_name='panda-3cam_realsense'):
    """
    Generate robot segmentation maps using YOLOv8-seg (pre-trained on COCO).
    Filters detected objects by keypoint overlap and object class.
    
    Args:
        num_samples: number of samples to generate segmentations for
        dataset_name: dataset to sample from ('panda-3cam_kinect360', 'panda-3cam_azure', 'panda-3cam_realsense')
    """
    try:
        from transformers import pipeline
        from PIL import Image as PILImage
    except ImportError:
        print("Error: transformers library not installed. Install with:")
        print("  pip install transformers torch")
        return
    
    # Load YOLOv8-seg segmentation model
    print(f"\nLoading YOLOv8-seg pre-trained model...")
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Installing ultralytics...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
        from ultralytics import YOLO
    
    try:
        model = YOLO('yolov8m-seg.pt')  # Medium size, good balance
        print("✓ YOLOv8-seg model loaded successfully")
    except Exception as e:
        print(f"Error loading YOLOv8: {e}")
        print("Make sure ultralytics is installed: pip install ultralytics")
        return
    
    # Setup evaluation config
    eval_cfg = EvalConfig()
    eval_cfg.robot = 'panda'
    eval_cfg.urdf_path = urdf_path
    eval_cfg.ee_name = "panda_hand"
    eval_cfg.mesh_files = [
        mesh_base_dir + f"/link{i}/link{i}.obj" for i in range(8)
    ] + [mesh_base_dir + "/hand/hand.obj"]
    
    # Load dataset
    print(f"Loading dataset: {dataset_name}")
    dataset = PointCloudRegistrationDatasetReal(
        '/home/dbabic/dataset/real/',
        dataset_name,
        'panda',
        eval_cfg,
        'cpu',
        num_points=1024
    )
    
    # Create output directory
    seg_output_dir = os.path.join(root_dir, 'experiments/diffusion/segmentation_viz')
    os.makedirs(seg_output_dir, exist_ok=True)
    
    print(f"\nGenerating segmentation maps for {num_samples} samples...\n")
    indices = torch.randperm(len(dataset))[:min(num_samples, len(dataset))]
    
    for sample_idx, idx in enumerate(indices):
        batch = dataset[idx]
        
        # Extract image and convert to PIL
        img = batch['img']  # Shape: [C, H, W], values in [0, 1]
        img_display = img.permute(1, 2, 0).numpy()  # [H, W, C]
        
        # Ensure RGB
        if img_display.shape[2] == 1:
            img_display = np.repeat(img_display, 3, axis=2)
        
        # Convert to PIL Image
        img_uint8 = (img_display * 255).astype(np.uint8) if img_display.max() <= 1.0 else img_display.astype(np.uint8)
        pil_image = PILImage.fromarray(img_uint8)
        
        # Run YOLOv8 segmentation
        print(f"    Sample {sample_idx}: Running YOLOv8 inference...")
        results = model.predict(img_uint8, conf=0.3, verbose=False)
        result = results[0]
        
        # Extract masks from YOLO result
        masks_list = []
        class_names = []
        confidences = []
        
        if result.masks is not None:
            for mask_tensor, class_id, conf in zip(result.masks.data, result.boxes.cls, result.boxes.conf):
                mask_np = mask_tensor.cpu().numpy().astype(bool)
                masks_list.append(mask_np.astype(float))
                class_names.append(result.names[int(class_id)])
                confidences.append(conf.cpu().item())
        
        print(f"      Generated {len(masks_list)} candidate masks")
        if len(masks_list) == 0:
            print(f"      WARNING: No objects detected!")
        else:
            detected_classes = set(class_names)
            print(f"      Classes detected: {', '.join(detected_classes)}")
        
        # Get keypoints for filtering
        if 'keypoints_2d_gt' in batch:
            keypoints_2d = batch['keypoints_2d_gt'].cpu().numpy()  # [N, 2]
            has_keypoints = True
        else:
            # Fallback: use image center as a single point
            h, w = img_display.shape[:2]
            keypoints_2d = np.array([[w/2, h/2]])
            has_keypoints = False

        # Filter masks and find best one (robot arm)
        best_mask_idx = 0
        best_score = 0
        img_h, img_w = img_display.shape[:2]
        min_size = 0.02  # Mask should be at least 2% of image (arm is thin)
        max_size = 0.7   # Mask should be at most 70% of image (avoid background)
        
        # Store all masks with their scores for debugging
        mask_scores = []
        
        for mask_idx, mask_np in enumerate(masks_list):
            # Calculate mask coverage
            mask_size = mask_np.sum() / mask_np.size
            
            # Count keypoints inside this mask
            keypoints_inside = 0
            for kp in keypoints_2d:
                x, y = int(kp[0]), int(kp[1])
                if 0 <= y < mask_np.shape[0] and 0 <= x < mask_np.shape[1]:
                    if mask_np[y, x] > 0:
                        keypoints_inside += 1
            
            # Scoring: prefer masks with more keypoints and reasonable size
            # If we have keypoints, strongly prefer masks containing them
            if has_keypoints:
                keypoint_ratio = keypoints_inside / len(keypoints_2d)  # 0-1
                score = keypoint_ratio * 2.0 + mask_size * 0.3  # Heavy weight on keypoints
            else:
                # Without keypoints, prefer medium-sized masks
                size_penalty = abs(mask_size - 0.3)  # Prefer ~30% coverage
                score = 1.0 - size_penalty
            
            # Add confidence score from YOLO
            score += confidences[mask_idx] * 0.5
            
            # Skip invalid masks but still record them
            is_valid = not (mask_size < min_size or mask_size > max_size)
            mask_scores.append({
                'idx': mask_idx,
                'score': score,
                'valid': is_valid,
                'mask_size': mask_size,
                'keypoints_inside': keypoints_inside,
                'mask': mask_np,
                'class': class_names[mask_idx],
                'confidence': confidences[mask_idx]
            })
            
            if is_valid and score > best_score:
                best_score = score
                best_mask_idx = mask_idx
        
        # Sort by score for easy inspection
        if len(mask_scores) > 0:
            mask_scores_sorted = sorted(mask_scores, key=lambda x: x['score'], reverse=True)
            print(f"      Top 5 masks by score:")
            for i, m in enumerate(mask_scores_sorted[:5]):
                status = "✓ VALID" if m['valid'] else "✗ INVALID"
                print(f"        {i+1}. Mask {m['idx']} ({m['class']}): score={m['score']:.3f}, size={m['mask_size']:.3f}, kpts={m['keypoints_inside']}/{len(keypoints_2d)}, conf={m['confidence']:.2f} {status}")
        else:
            mask_scores = []
            mask_scores_sorted = []
            best_mask_idx = 0
            best_score = 0
            print(f"      WARNING: No valid masks found!")
        
        # Use best mask if available
        if len(masks_list) > 0:
            seg_mask_np = masks_list[best_mask_idx].astype(float)  # [H, W]
            print(f"      Selected mask {best_mask_idx} ({class_names[best_mask_idx]}): {seg_mask_np.sum():.0f} pixels, score={best_score:.2f}")
        else:
            seg_mask_np = np.zeros_like(img_display[:,:,0])
            print(f"      No masks to select, using empty mask")
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image with keypoints
        ax0 = axes[0]
        ax0.imshow(img_display)
        ax0.scatter(keypoints_2d[:, 0], keypoints_2d[:, 1], c='lime', s=80, marker='x', linewidths=2, label='Keypoints')
        ax0.legend()
        ax0.set_title('Original Image with Robot Keypoints', fontsize=12, fontweight='bold')
        ax0.axis('off')
        
        # Segmentation mask
        im1 = axes[1].imshow(seg_mask_np, cmap='hot', vmin=0, vmax=1)
        if len(masks_list) > 0:
            mask_class = class_names[best_mask_idx] if best_mask_idx < len(class_names) else "unknown"
            axes[1].set_title(f'YOLOv8 Robot Mask (mask {best_mask_idx}/{len(masks_list)}, {mask_class})', fontsize=12, fontweight='bold')
        else:
            axes[1].set_title(f'YOLOv8 Robot Mask (no masks detected)', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1])
        
        # Overlay: red channel shows robot mask
        mask_3ch = np.stack([seg_mask_np, np.zeros_like(seg_mask_np), np.zeros_like(seg_mask_np)], axis=2)
        blended = 0.6 * img_display + 0.4 * mask_3ch
        axes[2].imshow(blended)
        axes[2].set_title('Segmentation Overlay (Red)', fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        # Save visualization
        output_path = os.path.join(seg_output_dir, f'seg_sample_{sample_idx:03d}_idx{idx}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Sample {sample_idx}: Saved to {output_path}")
        
        # Save all candidate masks in a grid for inspection
        if len(mask_scores_sorted) > 0:
            num_masks = len(mask_scores_sorted)
            cols = 6
            rows = (num_masks + cols - 1) // cols  # Ceiling division
            
            fig, axes = plt.subplots(rows, cols, figsize=(18, 3*rows))
            if rows == 1:
                axes = axes.reshape(1, -1)  # Ensure 2D array
            axes = axes.flatten()
            
            for plot_idx, mask_info in enumerate(mask_scores_sorted):
                ax = axes[plot_idx]
                mask_img = mask_info['mask']
                
                # Create colored mask: green for valid masks, red for invalid
                if mask_info['valid']:
                    # Green channel shows valid masks
                    colored = np.stack([np.zeros_like(mask_img), mask_img, np.zeros_like(mask_img)], axis=2)
                else:
                    # Red channel shows invalid masks
                    colored = np.stack([mask_img, np.zeros_like(mask_img), np.zeros_like(mask_img)], axis=2)
                
                # Blend with original image for context
                blended = 0.5 * img_display + 0.5 * colored
                ax.imshow(blended)
                
                # Title with score info
                title = f"Mask {mask_info['idx']} ({mask_info['class']})\nScore: {mask_info['score']:.3f}\nSize: {mask_info['mask_size']:.2%}\nKpts: {mask_info['keypoints_inside']}/{len(keypoints_2d)}\nConf: {mask_info['confidence']:.2f}"
                if mask_info['idx'] == best_mask_idx:
                    ax.set_title(title, fontsize=10, fontweight='bold', color='gold', bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
                else:
                    ax.set_title(title, fontsize=9)
                ax.axis('off')
            
            # Hide unused subplots
            for idx in range(len(mask_scores_sorted), len(axes)):
                axes[idx].axis('off')
            
            plt.tight_layout()
            all_masks_path = os.path.join(seg_output_dir, f'all_masks_sample_{sample_idx:03d}_idx{idx}.png')
            plt.savefig(all_masks_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  ✓ All masks saved to {all_masks_path}")
        else:
            print(f"  ⚠ No masks detected, skipping all_masks visualization")
    
    print(f"\n{'='*60}")
    print(f"Segmentation visualization complete!")
    print(f"Results saved to: {seg_output_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    # Option 1: Run inference on single sample with visualizations
    # run_inference(dataset_name='panda-3cam_kinect360', num_visualization_samples=5)
    
    # Option 1a: Generate robot point clouds from monocular depth
    generate_robot_point_clouds(num_samples=1, dataset_name='panda-3cam_kinect360')
    
    # Option 1b: Generate robot segmentation maps (YOLO-based, no depth)
    # generate_robot_segmentation(num_samples=5, dataset_name='panda-3cam_kinect360')
    
    # Option 2: Evaluate on specific dataset
    # evaluate_on_dataset('panda-3cam_kinect360', num_samples=50)
    # evaluate_on_dataset('panda-3cam_azure', num_samples=50)
    # evaluate_on_dataset('panda-3cam_realsense', num_samples=50)
    
    # Option 3: Evaluate on all three datasets (None = use all samples)
    #evaluate_all_datasets(num_samples_per_dataset=30)
    
    # Generate LaTeX table
    # summary_path = os.path.join(root_dir, 'experiments/diffusion/eval/summary_all_datasets.json')
    # if os.path.exists(summary_path):
    #     latex_table = generate_latex_table(summary_path)
    #     latex_output_path = os.path.join(root_dir, 'experiments/diffusion/eval/results_table.tex')
    #     save_latex_table(latex_table, latex_output_path)
    #     print("\n" + "="*60)
    #     print("Generated LaTeX Table:")
    #     print("="*60)
    #     print(latex_table)