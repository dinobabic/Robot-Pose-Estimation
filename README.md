# SE(3) Diffusion Model for Robot Pose Estimation

This project implements 6D robot pose estimation using SE(3) diffusion models and point cloud registration as proposed in paper **SE(3) Diffusion Model-based Point Cloud Registration
for Robust 6D Object Pose Estimation** (https://arxiv.org/abs/2310.17359). The approach uses a Deep Closest Point (DCP) network trained with a diffusion-based framework to estimate the pose of a Franka Emika Panda robot from sensor data.

## Overview

The method combines point cloud registration with diffusion models on the SE(3) manifold to achieve robust and accurate 6D pose estimation.

For a detailed technical description, please see the full report at `report.pdf`.

## Results
**Iterative Point Cloud Registration**
![Pose Comparison](visualization/sample_1323/iterative_registration.png)

**Evaluation**
![Evaluation](results.png)
