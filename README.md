# SE(3) Diffusion Model for Robot Pose Estimation

This project implements 6D robot pose estimation using SE(3) diffusion models and point cloud registration. The approach uses a Deep Closest Point (DCP) network trained with a diffusion-based framework to estimate the pose of a Franka Emika Panda robot from sensor data.

## Overview

The method combines point cloud registration with diffusion models on the SE(3) manifold to achieve robust and accurate 6D pose estimation. Unlike traditional approaches, this technique leverages the geometric structure of SE(3) transformations for improved performance.

For a detailed technical description, please see the full report at `report.pdf`.

## Results

**Pose Comparison - Ground Truth vs Predicted**
![Pose Comparison](visualization/pose_comparison_ALL.png)

**Iterative Point Cloud Registration**
![Point Cloud Registration](visualization/iterative_registration_ALL.png)

**Iterative Registration with Noisy Data**
![Noisy Registration](visualization/iterative_registration_ALL_noise.png)

## Key Results

- **Average Distance (ADD)**: 0.0045m on clean data
- **Robustness**: Maintains 0.0075m ADD even with 2cm noise
- **Significant improvement** over baseline methods (GISR, CtRNet)

## Quick Start

Train the model:
```bash
python run_train.py
```

Evaluate the model:
```bash
python run_test.py
```

See `config.py` for all available options.

## Citation

If you use this code, please cite the relevant work in your research.
