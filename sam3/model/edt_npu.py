import torch
import numpy as np
from scipy.ndimage import distance_transform_edt as scipy_edt


def edt_triton(data: torch.Tensor):
    """
    Computes the Euclidean Distance Transform (EDT) of a batch of binary images.
    NPU-compatible fallback using scipy (replaces triton CUDA kernel).

    Args:
        data: A tensor of shape (B, H, W) representing a batch of binary images.

    Returns:
        A tensor of the same shape as data containing the EDT.
    """
    assert data.dim() == 3
    B, H, W = data.shape
    device = data.device
    data_np = data.cpu().numpy().astype(np.float32)
    result = np.zeros_like(data_np)
    for i in range(B):
        result[i] = scipy_edt(data_np[i] == 0)
    return torch.from_numpy(result).to(device=device, dtype=data.dtype)