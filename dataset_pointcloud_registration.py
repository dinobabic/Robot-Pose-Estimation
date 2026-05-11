import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import cv2
import open3d as o3d
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset
from utils.camera_utils import get_camera_intrinsics, compute_intrinsics_for_render_after_resize_and_crop, intrisic_matrix_from_parameters
from utils.pose_utils import DREAM_Real_Poses

from PIL import Image

import torchvision.transforms as transforms
from torchvision.models.convnext import ConvNeXt_Tiny_Weights

from robot import PandaRobotArm
from diffusion_images.se3_math import se3_log_map, se3_exp_map
from renderer.mesh_renderer import PandaMeshRenderer

try:
    from pytorch3d.ops import corresponding_points_alignment
except ImportError:
    print("Warning: PyTorch3D not found. ICP alignment will not be available.")

class PointCloudRegistrationDatasetReal(Dataset):

    def __init__(self, root, dataset, robot_type, cfg, device, num_points=1024, sensor_noise_std=0.02):
        self.root = root
        self.dataset = dataset
        self.dataset_path = os.path.join(self.root, self.dataset)
        self.robot_type = robot_type
        self.cfg = cfg
        self.num_points = num_points
        self.device = device
        self.sensor_noise_std = sensor_noise_std  # std dev for Gaussian noise (meters)
        
        self.is_panda = (self.robot_type == "panda")
        self.data_key = "panda_joint" 

        self.frames = sorted(os.listdir(self.dataset_path))
        self.frames = [f for f in self.frames if ".json" in f]
        
        self.camera_file = self.frames[-1]
        self.frames = self.frames[:-1]

        # Initialize robot
        self.panda_robot = PandaRobotArm(urdf_path=cfg.urdf_path, ee_name=cfg.ee_name, device=self.device)
        self.mesh_renderer = PandaMeshRenderer(robot=self.panda_robot, mesh_files=cfg.mesh_files, device=self.device, batch_size=1, image_size=(480, 640))

        self.K = get_camera_intrinsics(os.path.join(self.dataset_path, self.camera_file)).to(self.device)

        self.transform = transforms.Compose([
                ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms(),
        ])

    def _sample_points_from_mesh(self, pose_se3, joint_angles):
        return self.mesh_renderer.sample_points_from_robot_mesh(
            joint_angles,
            pose_se3[:3, :3].unsqueeze(0),
            pose_se3[:3, 3].unsqueeze(0),
            num_samples=self.num_points
        )

    def _add_sensor_noise(self, points):
        """
        Add Gaussian noise to point cloud to mimic real sensor noise.
        
        Args:
            points: torch.Tensor of shape (N, 3) with 3D coordinates
            
        Returns:
            torch.Tensor with added noise
        """
        noise = torch.randn_like(points) * self.sensor_noise_std
        return points + noise

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        data_id = frame.split('.')[0]
        img_path = os.path.join(self.dataset_path, data_id + ".rgb.jpg")
        #mask_path = os.path.join(self.masks_dir, data_id + "_gt_mask.jpg")

        with open(os.path.join(self.dataset_path, frame)) as f:
            data = json.load(f)

        keypoints = data['objects'][0]['keypoints']
        joint_data = data["sim_state"]["joints"]
        joint_angles = np.array([joint_data[i]['position'] for i in range(len(joint_data)) if self.data_key in joint_data[i]['name']], dtype=np.float32)[:7]
        
        # Use same approach as EDMDatasetReal - take ALL keypoints, don't filter
        keypoints_dict = [keypoints[i] for i in range(len(keypoints))]
        keypoints_sorted = sorted(keypoints_dict, key=lambda d: d['name'])
        keypoints_2d = [keypoints_sorted[i]['projected_location'] for i in range(len(keypoints_sorted))]
        keypoints_3d = [keypoints_sorted[i]['location'] for i in range(len(keypoints_sorted))]
        
        # Use same adjustment logic as EDMDatasetReal
        keypoints_2d, keypoints_3d = self._adjust_robot_definition(keypoints_2d, keypoints_3d)
        keypoints_2d = np.array(keypoints_2d, dtype=np.float32)
        keypoints_3d = np.array(keypoints_3d, dtype=np.float32)
        keypoints_3d /= 100 # cm to m conversion

        input_img = self.pil_loader(img_path)
        if input_img is None:
            # If image loading failed, skip this sample and try the next one
            print(f"Skipping corrupted image {img_path}")
            return self.__getitem__((index + 1) % len(self.frames))

        #img = self.transform(input_img)
        img = transforms.ToTensor()(input_img)

        fx_fy_render, cx_cy_render, img_size_render = compute_intrinsics_for_render_after_resize_and_crop(self.K, self.cfg)
        K_render = intrisic_matrix_from_parameters(fx_fy_render, cx_cy_render)

        # mask=0
        # if os.path.exists(mask_path):
        #     to_tensor = transforms.ToTensor()
        #     mask = self.pil_loader(mask_path, mode='L')
        #     mask = to_tensor(mask)
        
        if "kinect360" in self.dataset:
            pose_gt = DREAM_Real_Poses.kinect360
        elif "realsense" in self.dataset:
            pose_gt = DREAM_Real_Poses.realsense
        elif "azure" in self.dataset:
            pose_gt = DREAM_Real_Poses.azure
        elif "orb" in self.dataset:
            pose_path = os.path.join(self.dataset_path, data_id + "_pose.npy")
            pose_gt = torch.from_numpy(np.load(pose_path)).squeeze().float()
            pose_gt = pose_gt[:3, :] # remove homogeneous row
        elif "panda" in self.dataset:
            pose_gt = DREAM_Real_Poses.kinect360

        # np.set_printoptions(suppress=True)
        #if self.is_panda:
        #    assert np.allclose(keypoints_2d[0], keypoints_2d[1], rtol=1e-01, atol=1e-08) and np.allclose(keypoints_2d[4], keypoints_2d[5], rtol=1e-01, atol=1e-08), "For panda_synth data, joint1 and joint2, joint5 and joint6 keypoints should be equal, an example is found where it's NOT TRUE."

        joint_angles = torch.from_numpy(joint_angles).to(self.device)
        
        # Sample model points at identity pose (reference/canonical frame)
        model_points = self._sample_points_from_mesh(torch.eye(4).to(self.device), joint_angles.unsqueeze(0))
        model_points_normal = self.cal_normal(model_points)
        model_points_normal = torch.from_numpy(model_points_normal).to(device=self.device, dtype=torch.float32)

        R_gt = pose_gt[:3, :3].to(self.device)
        t_gt = pose_gt[:3, 3].to(self.device)
        
        # Sample src points independently at GT pose (breaks 1-to-1 correspondence)
        # This is more realistic as it doesn't have perfect point correspondence
        pose_gt_4x4 = torch.eye(4).to(self.device)
        pose_gt_4x4[:3, :3] = R_gt
        pose_gt_4x4[:3, 3] = t_gt
        src_points = self._sample_points_from_mesh(pose_gt_4x4, joint_angles.unsqueeze(0))
        # Add sensor noise to mimic real sensor characteristics
        src_points = self._add_sensor_noise(src_points)
        src_points_normal = self.cal_normal(src_points)
        src_points_normal = torch.from_numpy(src_points_normal).to(device=self.device, dtype=torch.float32)
        
        # OLD APPROACH (commented for reference):
        # src_points = R_gt @ model_points[0].T + t_gt[:, None]
        # src_points = src_points.T.unsqueeze(0)
        # src_points_normal = self.cal_normal(src_points)
        # src_points_normal = torch.from_numpy(src_points_normal).to(device=self.device, dtype=torch.float32)


        # TEST
        # projected_model_points_2d = self.project_points(model_points.squeeze(0).cpu().numpy(), self.K.cpu().numpy())
        # self.visualize_projected_points(np.asarray(input_img), projected_model_points_2d, 'projected_model_points.png')
        # projected_src_points_2d = self.project_points(src_points.squeeze(0).cpu().numpy(), self.K.cpu().numpy())
        # self.visualize_projected_points(np.asarray(input_img), projected_src_points_2d, 'projected_src_points.png')

        # R_est, t_est = self.estimate_rigid_transform(model_points[0], src_points[0])
        # print("Estimated R:\n", R_est)
        # print("Estimated t:\n", t_est) 

        # self.visualize_sampled_cloud(src_points, 'src_points.png')
        # self.visualize_sampled_cloud(model_points, 'model_points.png')
        # self.visualize_image(input_img, 'input_image.png')
        # END TEST

        sample = {
            'data_id': data_id,
            'img_path': img_path,
            #'mask': mask,
            'img': img,
            'pose': pose_gt,
            'joint_angles_gt': joint_angles,
            #'keypoints_3d_gt': torch.from_numpy(keypoints_3d).to(self.device),
            'keypoints_2d_gt': torch.from_numpy(keypoints_2d).to(self.device),
            #'robot_base_2d': robot_base_2d.to(self.device),
            'K_orig': self.K.to(self.device),
            'K_render': K_render.to(self.device),
            'fx_fy_render': fx_fy_render.to(self.device),
            'cx_cy_render': cx_cy_render.to(self.device),
            'img_size_render': torch.Tensor(img_size_render),

            'src_points': src_points.squeeze(0),
            'src_points_normal': src_points_normal,
            'model_points': model_points.squeeze(0),
            'model_points_normal': model_points_normal,
        }
        
        return sample
    
    def _adjust_robot_definition(self, keypoints_2d, keypoints_3d):
        """Same adjustment logic as EDMDatasetReal - remove hand and duplicate some joints"""
        # Remove panda hand (first keypoint)
        keypoints_2d = keypoints_2d[1:]
        keypoints_3d = keypoints_3d[1:]

        # Set joints 1 and 2 to the same origin
        keypoints_2d[0] = keypoints_2d[1]
        keypoints_3d[0] = keypoints_3d[1]

        # Set joints 5 and 6 to the same origin
        keypoints_2d.insert(4, keypoints_2d[4])
        keypoints_3d.insert(4, keypoints_3d[4])
        return keypoints_2d, keypoints_3d

    def visualize_projected_points(self, img, points_2d, filename):
        img = img.copy()
        import math
        for point in points_2d:
            if math.isinf(point[0]) or math.isinf(point[1]) or math.isnan(point[0]) or math.isnan(point[1]):
                continue
            x, y = int(point[0]), int(point[1])
            cv2.circle(img, (x, y), 5, (255, 0, 0), -1)
        plt.imshow(img)
        plt.axis('off')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()

    def project_points(self, points_3d, K):
        points_2d = (K @ points_3d.T).T
        points_2d = points_2d[:, :2] / points_2d[:, 2:]
        return points_2d

    def estimate_rigid_transform(self, src, tgt):
        """
        src: (N, 3)
        tgt: (N, 3)
        Returns R, t such that: tgt ≈ src @ R.T + t
        """

        src_centroid = src.mean(dim=0)
        tgt_centroid = tgt.mean(dim=0)

        src_centered = src - src_centroid
        tgt_centered = tgt - tgt_centroid

        H = src_centered.T @ tgt_centered
        U, S, Vt = torch.linalg.svd(H)

        R = Vt.T @ U.T

        # Fix reflection
        if torch.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = tgt_centroid - src_centroid @ R.T

        return R, t
    
    def icp_point_to_point(self, src, tgt, max_iters=20, tol=1e-6):
        src = src.clone()
        tgt = tgt.clone()

        R_total = torch.eye(3, device=src.device)
        t_total = torch.zeros(3, device=src.device)

        prev_error = None

        for i in range(max_iters):
            dists = torch.cdist(src, tgt)
            indices = torch.argmin(dists, dim=1)
            tgt_matched = tgt[indices]

            src_centroid = src.mean(dim=0)
            tgt_centroid = tgt_matched.mean(dim=0)

            src_centered = src - src_centroid
            tgt_centered = tgt_matched - tgt_centroid

            H = src_centered.T @ tgt_centered
            U, S, Vt = torch.linalg.svd(H)

            R = Vt.T @ U.T

            if torch.det(R) < 0:
                Vt[-1, :] *= -1
                R = Vt.T @ U.T

            t = tgt_centroid - R @ src_centroid

            src = (R @ src.T).T + t

            R_total = R @ R_total
            t_total = R @ t_total + t

            mean_error = torch.mean(torch.norm(src - tgt_matched, dim=1))

            if prev_error is not None and torch.abs(prev_error - mean_error) < tol:
                break
            prev_error = mean_error

        return R_total, t_total
    
    def visualize_sampled_cloud(self, points, filename):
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

        plt.savefig(filename, dpi=300)
    
    def visualize_image(self, img, filename):
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        ax.imshow(img)
        ax.axis('off')
        ax.set_title('Input RGB Image')
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    def pil_loader(self, path, mode='RGB'):
        # open path as file to avoid ResourceWarning
        # (https://github.com/python-pillow/Pillow/issues/835)
        try:
            with Image.open(path) as img:
                if mode == 'RGB':
                    try:
                        return img.convert('RGB')
                    except:
                        print(f"Error converting {path} to RGB")
                        return None
                elif mode == 'L':
                    return img.convert('L')
        except:
            print(f"Error loading image {path}")
            return None
    
        
    def cal_normal(self, pcd, radius=0.1, max_nn=30):
        pcd = pcd.squeeze(0).detach().cpu().numpy()
        _pcd = o3d.geometry.PointCloud()
        _pcd.points = o3d.utility.Vector3dVector(pcd)
        _pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
        # o3d.geometry.estimate_normals(_pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
        normals = np.asarray(_pcd.normals)
        return normals

class PointCloudRegistrationDatasetSynthetic(Dataset):

    def __init__(self, root, dataset, robot_type, cfg, device, num_points=1024):
        self.root = root
        self.dataset = dataset
        self.dataset_path = os.path.join(self.root, self.dataset)
        self.robot_type = robot_type
        self.cfg = cfg
        self.num_points = num_points
        self.device = device
        
        self.is_panda = (self.robot_type == "panda")
        self.data_key = "panda_joint" 

        self.frames = sorted(os.listdir(self.dataset_path))
        self.frames = [f for f in self.frames if ".json" in f]
        
        self.objects_file = self.frames[-1]
        self.camera_file = self.frames[-2]
        self.frames = self.frames[:-2]

        # Initialize robot
        self.panda_robot = PandaRobotArm(urdf_path=cfg.urdf_path, ee_name=cfg.ee_name, device=self.device)
        self.mesh_renderer = PandaMeshRenderer(robot=self.panda_robot, mesh_files=cfg.mesh_files, device=self.device, batch_size=1, image_size=(480, 640))

        self.K = get_camera_intrinsics(os.path.join(self.dataset_path, self.camera_file)).to(self.device)

        self.transform = transforms.Compose([
                ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms(),
        ])

    def _sample_points_from_mesh(self, pose_se3, joint_angles):
        return self.mesh_renderer.sample_points_from_robot_mesh(
            joint_angles,
            pose_se3[:3, :3].unsqueeze(0),
            pose_se3[:3, 3].unsqueeze(0),
            num_samples=self.num_points
        )

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        data_id = frame.split('.')[0]
        img_path = os.path.join(self.dataset_path, data_id + ".rgb.jpg")
        #mask_path = os.path.join(self.masks_dir, data_id + "_gt_mask.jpg")

        with open(os.path.join(self.dataset_path, frame)) as f:
            data = json.load(f)


        keypoints = data['objects'][0]['keypoints']
        joint_data = data["sim_state"]["joints"]
        joint_angles = np.array([joint_data[i]['position'] for i in range(len(joint_data)) if self.data_key in joint_data[i]['name']], dtype=np.float32)[:7]
        keypoints_dict = [keypoints[i] for i in range(len(keypoints)) if self.data_key in keypoints[i]['name'] and len(keypoints[i]['name']) < 15]
        keypoints_sorted = sorted(keypoints_dict, key=lambda d: d['name'])
        keypoints_2d = np.array([keypoints_sorted[i]['projected_location'] for i in range(len(keypoints_sorted))], dtype=np.float32)
        keypoints_3d = np.array([keypoints_sorted[i]['location'] for i in range(len(keypoints_sorted))], dtype=np.float32)
        keypoints_3d /= 100 # cm to m conversion

        # remove panda hand
        keypoints_2d = keypoints_2d[:-1]
        keypoints_3d = keypoints_3d[:-1]

        input_img = self.pil_loader(img_path)
        if input_img is None:
            # If image loading failed, skip this sample and try the next one
            print(f"Skipping corrupted image {img_path}")
            return self.__getitem__((index + 1) % len(self.frames))

        img = self.transform(input_img)

        fx_fy_render, cx_cy_render, img_size_render = compute_intrinsics_for_render_after_resize_and_crop(self.K, self.cfg)
        K_render = intrisic_matrix_from_parameters(fx_fy_render, cx_cy_render)

        # mask=0
        # if os.path.exists(mask_path):
        #     to_tensor = transforms.ToTensor()
        #     mask = self.pil_loader(mask_path, mode='L')
        #     mask = to_tensor(mask)
        
        pose_path = os.path.join(self.dataset_path, data_id + "_pose.npy")
        pose_gt = torch.from_numpy(np.load(pose_path)).to(self.device).squeeze().float()
        pose_gt = pose_gt[:3, :] # remove homogeneous row

        robot_base_3d_obj = self.panda_robot.get_joint_3d_locations_from_angles(torch.from_numpy(joint_angles[np.newaxis, :]).to(self.device)).squeeze(0)
        robot_base_3d_obj = robot_base_3d_obj[0]
        robot_base_3d_obj[2] = robot_base_3d_obj[2] - self.panda_robot.joint_01_length
        robot_base_2d = pose_gt[:3, :3] @ robot_base_3d_obj + pose_gt[:3, 3]
        robot_base_2d = robot_base_2d / robot_base_2d[2]
        robot_base_2d = (self.K @ robot_base_2d)[:2]

        # np.set_printoptions(suppress=True)
        if self.is_panda:
            assert np.allclose(keypoints_2d[0], keypoints_2d[1], rtol=1e-01, atol=1e-08) and np.allclose(keypoints_2d[4], keypoints_2d[5], rtol=1e-01, atol=1e-08), "For panda_synth data, joint1 and joint2, joint5 and joint6 keypoints should be equal, an example is found where it's NOT TRUE."

        joint_angles = torch.from_numpy(joint_angles).to(self.device)
        
        # Sample model points at identity pose (reference/canonical frame)
        model_points = self._sample_points_from_mesh(torch.eye(4).to(self.device), joint_angles.unsqueeze(0))
        model_points_normal = self.cal_normal(model_points)
        model_points_normal = torch.from_numpy(model_points_normal).to(device=self.device, dtype=torch.float32)

        R_gt = pose_gt[:3, :3]
        t_gt = pose_gt[:3, 3]
        
        # Sample src points independently at GT pose (breaks 1-to-1 correspondence)
        # This is more realistic as it doesn't have perfect point correspondence
        pose_gt_4x4 = torch.eye(4).to(self.device)
        pose_gt_4x4[:3, :3] = R_gt
        pose_gt_4x4[:3, 3] = t_gt
        src_points = self._sample_points_from_mesh(pose_gt_4x4, joint_angles.unsqueeze(0))
        src_points_normal = self.cal_normal(src_points)
        src_points_normal = torch.from_numpy(src_points_normal).to(device=self.device, dtype=torch.float32)
        
        # OLD APPROACH (commented for reference):
        # src_points = R_gt @ model_points[0].T + t_gt[:, None]
        # src_points = src_points.T.unsqueeze(0)
        # src_points_normal = self.cal_normal(src_points)
        # src_points_normal = torch.from_numpy(src_points_normal).to(device=self.device, dtype=torch.float32)


        # TEST
        # projected_model_points_2d = self.project_points(model_points.squeeze(0).cpu().numpy(), self.K.cpu().numpy())
        # self.visualize_projected_points(np.asarray(input_img), projected_model_points_2d, 'projected_model_points.png')
        # projected_src_points_2d = self.project_points(src_points.squeeze(0).cpu().numpy(), self.K.cpu().numpy())
        # self.visualize_projected_points(np.asarray(input_img), projected_src_points_2d, 'projected_src_points.png')

        # R_est, t_est = self.estimate_rigid_transform(model_points[0], src_points[0])
        # print("Estimated R:\n", R_est)
        # print("Estimated t:\n", t_est) 

        # self.visualize_sampled_cloud(src_points, 'src_points.png')
        # self.visualize_sampled_cloud(model_points, 'model_points.png')
        # self.visualize_image(input_img, 'input_image.png')
        # END TEST

        sample = {
            'data_id': data_id,
            'img_path': img_path,
            #'mask': mask,
            'img': img,
            'pose': pose_gt,
            'joint_angles_gt': joint_angles,
            'keypoints_3d_gt': torch.from_numpy(keypoints_3d).to(self.device),
            'keypoints_2d_gt': torch.from_numpy(keypoints_2d).to(self.device),
            'robot_base_2d': robot_base_2d.to(self.device),
            'K_orig': self.K.to(self.device),
            'K_render': K_render.to(self.device),
            'fx_fy_render': fx_fy_render.to(self.device),
            'cx_cy_render': cx_cy_render.to(self.device),
            'img_size_render': torch.Tensor(img_size_render),

            'src_points': src_points.squeeze(0),
            'src_points_normal': src_points_normal,
            'model_points': model_points.squeeze(0),
            'model_points_normal': model_points_normal,
        }
        
        return sample
    
    def visualize_projected_points(self, img, points_2d, filename):
        img = img.copy()
        import math
        for point in points_2d:
            if math.isinf(point[0]) or math.isinf(point[1]) or math.isnan(point[0]) or math.isnan(point[1]):
                continue
            x, y = int(point[0]), int(point[1])
            cv2.circle(img, (x, y), 5, (255, 0, 0), -1)
        plt.imshow(img)
        plt.axis('off')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()

    def project_points(self, points_3d, K):
        points_2d = (K @ points_3d.T).T
        points_2d = points_2d[:, :2] / points_2d[:, 2:]
        return points_2d

    def estimate_rigid_transform(self, src, tgt):
        """
        src: (N, 3)
        tgt: (N, 3)
        Returns R, t such that: tgt ≈ src @ R.T + t
        """

        src_centroid = src.mean(dim=0)
        tgt_centroid = tgt.mean(dim=0)

        src_centered = src - src_centroid
        tgt_centered = tgt - tgt_centroid

        H = src_centered.T @ tgt_centered
        U, S, Vt = torch.linalg.svd(H)

        R = Vt.T @ U.T

        # Fix reflection
        if torch.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = tgt_centroid - src_centroid @ R.T

        return R, t
    
    def icp_point_to_point(self, src, tgt, max_iters=20, tol=1e-6):
        src = src.clone()
        tgt = tgt.clone()

        R_total = torch.eye(3, device=src.device)
        t_total = torch.zeros(3, device=src.device)

        prev_error = None

        for i in range(max_iters):
            dists = torch.cdist(src, tgt)
            indices = torch.argmin(dists, dim=1)
            tgt_matched = tgt[indices]

            src_centroid = src.mean(dim=0)
            tgt_centroid = tgt_matched.mean(dim=0)

            src_centered = src - src_centroid
            tgt_centered = tgt_matched - tgt_centroid

            H = src_centered.T @ tgt_centered
            U, S, Vt = torch.linalg.svd(H)

            R = Vt.T @ U.T

            if torch.det(R) < 0:
                Vt[-1, :] *= -1
                R = Vt.T @ U.T

            t = tgt_centroid - R @ src_centroid

            src = (R @ src.T).T + t

            R_total = R @ R_total
            t_total = R @ t_total + t

            mean_error = torch.mean(torch.norm(src - tgt_matched, dim=1))

            if prev_error is not None and torch.abs(prev_error - mean_error) < tol:
                break
            prev_error = mean_error

        return R_total, t_total
    
    def visualize_sampled_cloud(self, points, filename):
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

        plt.savefig(filename, dpi=300)
    
    def visualize_image(self, img, filename):
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        ax.imshow(img)
        ax.axis('off')
        ax.set_title('Input RGB Image')
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    def pil_loader(self, path, mode='RGB'):
        # open path as file to avoid ResourceWarning
        # (https://github.com/python-pillow/Pillow/issues/835)
        try:
            with Image.open(path) as img:
                if mode == 'RGB':
                    try:
                        return img.convert('RGB')
                    except:
                        print(f"Error converting {path} to RGB")
                        return None
                elif mode == 'L':
                    return img.convert('L')
        except:
            print(f"Error loading image {path}")
            return None
    
        
    def cal_normal(self, pcd, radius=0.1, max_nn=30):
        pcd = pcd.squeeze(0).detach().cpu().numpy()
        _pcd = o3d.geometry.PointCloud()
        _pcd.points = o3d.utility.Vector3dVector(pcd)
        _pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
        # o3d.geometry.estimate_normals(_pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
        normals = np.asarray(_pcd.normals)
        return normals



if __name__ == "__main__":
    # Test syntghetic dataset loading
    # from config import EvalConfig
    
    # cfg = EvalConfig()
    # cfg.robot = 'panda'
    # urdf_path = "/home/dbabic/diffusion-robot-pose/urdfs/Panda/panda.urdf"
    # mesh_base_dir = '/home/dbabic/diffusion-robot-pose/urdfs/Panda/meshes/visual'
    # cfg.urdf_path = urdf_path
    # cfg.ee_name = "panda_hand"
    # cfg.mesh_files = [
    #     mesh_base_dir + f"/link{i}/link{i}.obj" for i in range(8)
    # ] + [mesh_base_dir + "/hand/hand.obj"]
    
    # device = 'cuda' if torch.cuda.is_available else 'cpu' 
    
    # dataset = PointCloudRegistrationDatasetSynthetic(
    #     '/home/dbabic/synth_dataset/',
    #     'panda_synth_train_dr',
    #     'panda',
    #     cfg,
    #     device,
    #     num_points=4096
    # )
    
    # sample = dataset[0]
    # print(f"Sample keys: {sample.keys()}")
    # print(f"Ground truth pose:\n{sample['pose']}")

    # Test real dataset loading
    from config import EvalConfig
    
    cfg = EvalConfig()
    cfg.robot = 'panda'
    urdf_path = "/home/dbabic/diffusion-robot-pose/urdfs/Panda/panda.urdf"
    mesh_base_dir = '/home/dbabic/diffusion-robot-pose/urdfs/Panda/meshes/visual'
    cfg.urdf_path = urdf_path
    cfg.ee_name = "panda_hand"
    cfg.mesh_files = [
        mesh_base_dir + f"/link{i}/link{i}.obj" for i in range(8)
    ] + [mesh_base_dir + "/hand/hand.obj"]
    
    device = 'cuda' if torch.cuda.is_available else 'cpu' 
    
    dataset = PointCloudRegistrationDatasetReal(
        '/home/dbabic/dataset/real/',
        'panda-3cam_kinect360',
        'panda',
        cfg,
        device,
        num_points=4096
    )
    
    sample = dataset[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"Ground truth pose:\n{sample['pose']}")