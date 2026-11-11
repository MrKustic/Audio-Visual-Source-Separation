import torch
import torch.nn.functional as F
from torch import nn


class TFARBlock(nn.Module):
    """Reconstruct local features from global features in one or two dimensions."""

    def __init__(self, channels, conv_kernel=4, is2d=True):
        super().__init__()
        conv_type = nn.Conv2d if is2d else nn.Conv1d

        def conv():
            return nn.Sequential(
                conv_type(
                    channels,
                    channels,
                    kernel_size=conv_kernel,
                    padding="same",
                    groups=channels,
                    bias=False,
                ),
                nn.GroupNorm(1, channels) if is2d else nn.BatchNorm1d(channels),
            )

        self.W1 = conv()
        self.W2 = conv()
        self.W3 = conv()

    def forward(self, m, n):
        """Fuse local m and global n, returning a tensor with the shape of m."""
        size = m.shape[2:]
        gate = F.interpolate(torch.sigmoid(self.W1(n)), size=size, mode="nearest")
        value = F.interpolate(self.W3(n), size=size, mode="nearest")
        return gate * self.W2(m) + value


def reconstruct_scales(x, scales, inject, merge):
    """Inject global features into each scale and merge from coarse to fine."""
    fused = [block(local, x) for block, local in zip(inject, scales)]
    x = fused[-1]
    for i in range(len(scales) - 2, -1, -1):
        x = merge[i](fused[i], x) + scales[i]
    return x
