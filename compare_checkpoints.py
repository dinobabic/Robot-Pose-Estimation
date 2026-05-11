"""
Quick evaluation script to compare different model checkpoints.
"""

import os
import sys
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# Add parent directory to path
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_dir)

from diffusion.diffusion_point_cloud.dcp import DCP
from diffusion.diffusion_point_cloud.dataset_pointcloud_registration import PointCloudRegistrationDatasetTensor
from config import EvalConfig


def quick_eval(model_path, num_samples=50):
    """Quick evaluation on a single model."""
    device = 'cuda:0'
    batch_size = 8
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return None
    
    # Load dataset
    eval_cfg = EvalConfig()
    eval_cfg.robot = 'panda'
    urdf_path = "/home/dbabic/diffusion-robot-pose/urdfs/Panda/panda.urdf"
    mesh_base_dir = '/home/dbabic/diffusion-robot-pose/urdfs/Panda/meshes/visual'
    eval_cfg.urdf_path = urdf_path
    eval_cfg.ee_name = "panda_hand"
    eval_cfg.mesh_files = [
        mesh_base_dir + f"/link{i}/link{i}.obj" for i in range(8)
    ] + [mesh_base_dir + "/hand/hand.obj"]
    
    dataset = PointCloudRegistrationDatasetTensor(
        '/home/dbabic/synth_dataset/',
        'panda_synth_train_dr',
        'panda',
        eval_cfg,
        num_points=1024,
        split='train'
    )
    
    # Random sample
    dataset_size = len(dataset)
    indices = np.random.choice(dataset_size, num_samples, replace=False)
    test_subset = Subset(dataset, indices)
    
    loader = DataLoader(test_subset, batch_size=batch_size, num_workers=0, pin_memory=True)
    
    # Load model
    class Args:
        emb_dims = 256
        emb_nn = 'pointnet'
        pointer = 'transformer'
        n_blocks = 2
        dropout = 0.0
        ff_dims = 1024
        n_heads = 4
        head = 'svd'
    
    model = DCP(Args())
    state_dict = torch.load(model_path, map_location=device)
    if 'module.' in list(state_dict.keys())[0]:
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    # Quick eval
    rotation_errors = []
    
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            
            X = batch['source_points']
            Y = batch['model_points']
            T_gt = batch['T_gt_4x4']
            
            X_normal = torch.zeros_like(X)
            Y_normal = torch.zeros_like(Y)
            
            input_data = {
                'src_pcd': X,
                'model_pcd': Y,
                'src_pcd_normal': X_normal,
                'model_pcd_normal': Y_normal,
            }
            
            Rs_pred, ts_pred = model(input_data)
            R_gt = T_gt[:, :3, :3]
            
            # Compute rotation error
            if Rs_pred.shape[0] > 1:
                trace = torch.diagonal(torch.bmm(Rs_pred.transpose(1, 2), R_gt), dim1=1, dim2=2).sum(dim=1)
            else:
                trace = torch.trace(Rs_pred[0].T @ R_gt[0]).unsqueeze(0)
            
            trace = torch.clamp(trace / 2, -1, 1)
            angle = torch.acos(trace)
            rot_err = torch.rad2deg(angle)
            
            rotation_errors.extend(rot_err.cpu().numpy())
    
    mean_rot_err = np.mean(rotation_errors)
    std_rot_err = np.std(rotation_errors)
    
    return {
        'model': os.path.basename(model_path),
        'mean_rot_err': mean_rot_err,
        'std_rot_err': std_rot_err,
        'min_rot_err': np.min(rotation_errors),
        'max_rot_err': np.max(rotation_errors),
    }


def compare_checkpoints(results_dir, num_samples=50):
    """Compare all checkpoints in a results directory."""
    print("\n" + "="*80)
    print("CHECKPOINT COMPARISON")
    print("="*80 + "\n")
    
    # Find all model files
    model_files = sorted([f for f in os.listdir(results_dir) if f.endswith('.pth')])
    
    # Sort by epoch then batch
    def sort_key(filename):
        # Extract epoch and batch number
        parts = filename.replace('model_epoch', '').replace('.pth', '').split('_batch')
        epoch = int(parts[0])
        batch = int(parts[1]) if len(parts) > 1 else 0
        return (epoch, batch)
    
    model_files.sort(key=sort_key)
    
    print(f"Found {len(model_files)} checkpoints in {results_dir}\n")
    print(f"Evaluating each on {num_samples} samples...\n")
    
    results = []
    for model_file in model_files:
        model_path = os.path.join(results_dir, model_file)
        print(f"Evaluating: {model_file}...", end=" ")
        
        result = quick_eval(model_path, num_samples=num_samples)
        if result:
            results.append(result)
            print(f"✓ Mean Rot Error: {result['mean_rot_err']:6.2f}° ± {result['std_rot_err']:6.2f}°")
        else:
            print("✗ Failed")
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80 + "\n")
    print(f"{'Model':<40} {'Mean Rot Err':<15} {'Std':<10} {'Min/Max':<15}")
    print("-" * 80)
    
    for result in results:
        min_max = f"{result['min_rot_err']:.1f}°/{result['max_rot_err']:.1f}°"
        print(f"{result['model']:<40} {result['mean_rot_err']:>6.2f}°        "
              f"{result['std_rot_err']:>6.2f}°    {min_max:<15}")
    
    # Find best model
    best_result = min(results, key=lambda x: x['mean_rot_err'])
    print("\n" + "="*80)
    print(f"✅ Best Model: {best_result['model']}")
    print(f"   Mean Rotation Error: {best_result['mean_rot_err']:.2f}°")
    print("="*80 + "\n")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=str, default="./results/DiffusionDCP-panda-small-diffusion_200_0.00010_0.05_0.05_0.03",
                       help='Results directory to compare')
    parser.add_argument('--samples', type=int, default=50, help='Number of samples per eval')
    args = parser.parse_args()
    
    if os.path.isdir(args.dir):
        compare_checkpoints(args.dir, num_samples=args.samples)
    else:
        print(f"Directory not found: {args.dir}")
