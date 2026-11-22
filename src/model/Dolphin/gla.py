import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.model.Dolphin.utils import MHSA, Heat1d


class CSA(nn.Module):
    """
    Implement Channel-Spatial Attention Module for the GLA block.
    """

    def __init__(self, input_dim, num_heads, dropout=0.05):
        """
        Args:
            input_dim (int): number of input channels.
            num_heads (int): number of heads.
            dropout (float): probability for the dropout layer.
        """
        super().__init__()
        assert input_dim % num_heads == 0

        self.layer_norm_gate = nn.LayerNorm(input_dim)

        self.mhsa = MHSA(input_dim, num_heads, dropout)
        self.linear_gate = nn.Linear(input_dim, input_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input: Tensor, pos_embeds: Tensor):
        """
        Args:
            input (Tensor): input tensor of shape (B, input_dim, L).
            pos_embeds (Tensor): positional embeddings tesnor of shape (L, L, input_dim // num_heads).
        Returns:
            output (Tensor): output tensor of shape (B, input_dim, L).
        """
        hidden_length = pos_embeds.shape[0]
        input_length = input.shape[2]

        x = F.adaptive_avg_pool1d(input, output_size=hidden_length)

        attention = self.mhsa(x, pos_embeds)
        attention = F.interpolate(attention, size=input_length)

        gate = self.layer_norm_gate(input.transpose(1, 2))
        gate = self.linear_gate(gate)
        gate = self.sigmoid(gate).transpose(1, 2)

        output = input + gate * attention
        return output


class FFN(nn.Module):
    """
    Implement Feed-Forward Network Module for the GLA block.
    """

    def __init__(self, input_dim, dropout=0.05):
        """
        Args:
            input_dim (int): number of input channels.
            dropout (float): probability for the dropout layer.
        """
        super().__init__()
        assert input_dim % 2 == 0

        self.layer_norm = nn.LayerNorm(input_dim)

        expand_dim = input_dim * 3
        self.expand_linear = nn.Linear(input_dim, expand_dim)
        self.dw_conv = nn.Conv1d(
            expand_dim, expand_dim, kernel_size=3, padding=1, groups=expand_dim
        )

        self.glu = nn.GLU(dim=-1)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.linear_out = nn.Linear(expand_dim // 2, input_dim)
        self.layer_scale = nn.Parameter(torch.full((input_dim,), fill_value=1e-5))

    def forward(self, input: Tensor):
        """
        Args:
            input (Tensor): input tensor of shape (B, input_dim, L).
        Returns:
            output (Tensor): output tensor of shape (B, input_dim, L).
        """
        x = self.layer_norm(input.transpose(1, 2))
        x = self.expand_linear(x)

        x = self.dw_conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.glu(x)
        x = self.dropout1(x)
        x = self.linear_out(x)
        x = self.dropout2(x)

        layer_scale = self.layer_scale.to(x.dtype)
        x = layer_scale * x

        output = input + x.transpose(1, 2)
        return output


class HDA(nn.Module):
    """
    Implement Heat Diffusion Attention Module for the GLA block.
    """

    def __init__(self, input_dim, dropout=0.05, use_diffusion=True):
        """
        Args:
            input_dim (int): number of input channels.
            dropout (float): probability for the dropout layer.
            use_diffusion (bool): if True, use diffusion.
        """
        super().__init__()

        self.layers = nn.Sequential(
            Heat1d(input_dim, use_diffusion),
            nn.GroupNorm(1, input_dim),
            nn.Conv1d(
                input_dim, input_dim, kernel_size=65, padding=32, groups=input_dim
            ),
            nn.GELU(),
            nn.Conv1d(input_dim, input_dim, kernel_size=3, padding=1, groups=input_dim),
            nn.Dropout(dropout),
            nn.GroupNorm(1, input_dim),
        )

        self.layer_scale = nn.Parameter(torch.full((input_dim,), fill_value=1e-5))

    def forward(self, input: Tensor):
        """
        Args:
            input (Tensor): input tensor of shape (B, input_dim, L).
        Returns:
            output (Tensor): output tensor of shape (B, input_dim, L).
        """
        x = self.layers(input)

        layer_scale = self.layer_scale.to(x.dtype)
        output = input + x * layer_scale.unsqueeze(-1)
        return output


class GLA(nn.Module):
    """
    Implement Global-Local Attention Module.
    """

    def __init__(self, input_dim, num_heads, dropout=0.05, use_diffusion=True):
        """
        Args:
            input_dim (int): number of input channels.
            num_heads (int): number of heads.
            dropout (float): probability for the dropout layer.
            use_diffusion (bool): if True, use diffusion in HDA block.
        """
        super().__init__()

        self.csa = CSA(input_dim, num_heads, dropout)
        self.ffn_ga = FFN(input_dim, dropout)

        self.hda = HDA(input_dim, dropout, use_diffusion)
        self.ffn_la = FFN(input_dim, dropout)

    def forward(self, input: Tensor, pos_embeds: Tensor):
        """
        Args:
            input (Tensor): input tensor of shape (B, input_dim, L).
            pos_embeds (Tensor): positional embeddings tesnor of shape (L, L, input_dim / num_heads).
        Returns:
            output (Tensor): output tensor of shape (B, input_dim, L).
        """
        # global attention
        x = self.csa(input, pos_embeds)
        x = self.ffn_ga(x)

        # local attention
        x = self.hda(x)
        x = self.ffn_la(x)

        return x
