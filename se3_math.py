from pytorch3d.transforms import se3_log_map as _p3d_se3_log_map, se3_exp_map as _p3d_se3_exp_map

from torch import Tensor
import torch

def se3_exp_map(twist: Tensor) -> Tensor:
    """Exponential map from se(3) Lie algebra to SE(3) Lie group.
    Wraps PyTorch3D's se3_exp_map.

    Args:
        twist: (B, 6) tensor where [:, :3] is rotation and [:, 3:] is translation
    Returns:
        (B, 4, 4) batch of SE(3) transformation matrices in column-major [R t; 0 1] form
    """
    twist_p3d = torch.cat([twist[:, 3:], twist[:, :3]], dim=1)
    return _p3d_se3_exp_map(twist_p3d).permute(0, 2, 1) # Transpose back to column-major [R t; 0 1]


def se3_log_map(T: Tensor) -> Tensor:
    """Logarithmic map from SE(3) Lie group to se(3) Lie algebra.
    Wraps PyTorch3D's se3_log_map.

    Args:
        T: (B, 4, 4) batch of SE(3) transformation matrices in column-major [R t; 0 1] form
    Returns:
        (B, 6) twist vectors where [:, :3] is rotation and [:, 3:] is translation
    """
    # Enforce a clean bottom row to avoid PyTorch3D's strict check
    # (torch.inverse and chained matmuls introduce float errors in [0,0,0,1])
    T = T.clone()
    T[:, 3, :] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=T.device, dtype=T.dtype)
    # Transpose to row-major [R 0; T 1] for pytorch3d
    twist_p3d = _p3d_se3_log_map(T.permute(0, 2, 1))
    return torch.cat([twist_p3d[:, 3:], twist_p3d[:, :3]], dim=1) 



