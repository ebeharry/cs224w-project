"""
This sample code is taken directly from https://github.com/GraphDetec/MGTAB/tree/main
"""
import torch


def sample_mask(idx, l):
    """Create a boolean node mask.

    Args:
        idx: Indices of the nodes to select.
        l: Total number of nodes.

    Returns:
        Bool tensor of length l that is True at idx.
    """
    mask = torch.zeros(l)
    mask[idx] = 1
    return torch.as_tensor(mask, dtype=torch.bool)