import torch

def compute_motion_mask(
    img_t: torch.Tensor,
    img_t1: torch.Tensor,
):
    """
    img_t, img_t1: (B, 3, H, W), values in [0,1]
    Returns:
        mask: (B, 1, H, W) where 1 = static, 0 = moving
    """
    B, _, H, W = img_t.shape
    return torch.ones((B, 1, H, W), device=img_t.device)
