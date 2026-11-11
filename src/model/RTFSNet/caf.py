import torch
import torch.nn.functional as F
from torch import nn


class CrossDimensionalAttentionFusionBlock(nn.Module):
    """Fuse audio and video features using attention and gated branches."""

    def __init__(self, ca, cv, h):
        """
        Args:
            ca (int): number of audio feature channels.
            cv (int): number of video feature channels; must be divisible by ca.
            h (int): number of attention heads.
        """
        super().__init__()
        self.ca = ca
        self.cv = cv
        self.h = h

        self.P1 = nn.Sequential(
            nn.Conv2d(in_channels=ca, out_channels=ca, kernel_size=1, groups=ca),
            nn.GroupNorm(1, ca),
        )
        self.P2 = nn.Sequential(
            nn.Conv2d(in_channels=ca, out_channels=ca, kernel_size=1, groups=ca),
            nn.GroupNorm(1, ca),
        )
        self.F1 = nn.Sequential(
            nn.Conv1d(in_channels=cv, out_channels=ca * h, kernel_size=1, groups=ca),
            nn.GroupNorm(1, ca * h),
        )
        self.F2 = nn.Sequential(
            nn.Conv1d(in_channels=cv, out_channels=ca, kernel_size=1, groups=ca),
            nn.GroupNorm(1, ca),
        )

    def forward(self, a1, v1):
        """
        Args:
            a1 (Tensor): audio features of shape (B, Ca, Ta, F).
            v1 (Tensor): video features of shape (B, Cv, Tv).
        Returns:
            Tensor: fused features of shape (B, Ca, Ta, F).
        """
        B, _, T_v = v1.shape
        _, C_a, T_a, _ = a1.shape

        a_val = self.P1(a1)  # [B, Ca, Ta, F]
        v_h = self.F1(v1).view(B, C_a, self.h, T_v)  # [B, Ca, h, Tv]
        v_m = v_h.mean(dim=2)  # [B, Ca, Tv]
        v_attn = torch.softmax(v_m, dim=-1)  # [B, Ca, Tv]
        v_attn = F.interpolate(v_attn, size=T_a, mode="nearest")  # [B, Ca, Ta]

        f1 = a_val * v_attn.unsqueeze(-1)  # [B, Ca, Ta, F]

        a_gate = F.relu(self.P2(a1))  # [B, Ca, Ta, F]
        v_key = self.F2(v1)  # [B, Ca, Tv]
        v_key = F.interpolate(v_key, size=T_a, mode="nearest")  # [B, Ca, Ta]

        f2 = a_gate * v_key.unsqueeze(-1)  # [B, Ca, Ta, F]

        a2 = f1 + f2
        return a2
