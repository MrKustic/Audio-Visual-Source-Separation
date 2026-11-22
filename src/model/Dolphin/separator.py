import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.model.Dolphin.gla import FFN, GLA
from src.model.Dolphin.utils import MHSA, TDA, Conv1dBlock, PositionalEncoder


class SeparatorEncoder(nn.Module):
    """
    Implement Encoder Layer for the Separator Module.
    """

    def __init__(
        self, input_dim, num_gla_layers, num_heads, dropout, use_diffusion=True
    ):
        """
        Args:
            input_dim (int): number of input channels.
            num_gla_layers (int): number of the GLA layers.
            num_heads (int): number of heads.
            dropout (float): probability for the dropout layer.
            use_diffusion (bool): if True, use diffusion in HDA block.
        """
        super().__init__()

        self.gla_layers = nn.ModuleList(
            [
                GLA(input_dim, num_heads, dropout, use_diffusion)
                for _ in range(num_gla_layers)
            ]
        )

        self.downsample = Conv1dBlock(
            input_dim,
            input_dim,
            kernel_size=5,
            stride=2,
            padding=2,
            groups=input_dim,
            norm="global_layer_norm",
            activation=nn.GELU,
        )

    def forward(self, x: Tensor, pos_embeds: Tensor):
        """
        Args:
            x (Tensor): input tensor of shape (B, input_dim, L).
            pos_embeds (Tensor): positional embeddings tensor of shape (L, L, head_dim).
        Returns:
            x (Tensor): output tensor of shape (B, input_dim, L // 2).
            residual (Tensor): residual tensor of shape (B, input_dim, L).
        """
        for layer in self.gla_layers:
            x = layer(x, pos_embeds)
        residual = x
        x = self.downsample(x)
        return x, residual


class SeparatorDecoder(nn.Module):
    """
    Implement Decoder Layer for the Separator Module.
    """

    def __init__(
        self, input_dim, num_gla_layers, num_heads, dropout, use_diffusion=True
    ):
        """
        Args:
            input_dim (int): number of input channels.
            num_gla_layers (int): number of the GLA layers.
            num_heads (int): number of heads.
            dropout (float): probability for the dropout layer.
            use_diffusion (bool): if True, use diffusion in HDA block.
        """
        super().__init__()

        self.fusing_layer = TDA(input_dim)
        self.gla_layers = nn.ModuleList(
            [
                GLA(input_dim, num_heads, dropout, use_diffusion)
                for _ in range(num_gla_layers)
            ]
        )

    def forward(self, local_att: Tensor, global_att: Tensor, pos_embeds: Tensor):
        """
        Args:
            local_att (Tensor): local attention tensor of shape (B, input_dim, L).
            global_att (Tensor): global attention tensor of shape (B, input_dim, L // 2)
            pos_embeds (Tensor): positional embeddings tensor of shape (L, L, input_dim // num_heads).
        Returns:
            x (Tensor): output tensor of shape (B, input_dim, L).
        """
        x = self.fusing_layer(local_att, global_att)

        for layer in self.gla_layers:
            x = layer(x, pos_embeds)

        return x


class Separator(nn.Module):
    """
    Implement Separator Module. It extracts embeddings of the target audio from the fused embeddings tensor.
    """

    def __init__(
        self,
        input_dim,
        num_heads,
        num_layers=4,
        num_encoder_gla_layers=2,
        num_decoder_gla_layers=3,
        dropout=0.05,
        pos_encoder_max_value=2000,
        use_diffusion=True,
    ):
        """
        Args:
            input_dim (int): number of input channels.
            num_heads (int): number of heads.
            num_layers (int): number of the encoder and decoder layers.
            num_encoder_gla_layers (int): number of the GLA layers in each encoder block.
            num_decoder_gla_layers (int): number of the GLA layers in each decoder block.
            dropout (float): probability for the dropout layer.
            pos_encoder_max_value (int): maximum distinguishable difference in indices for the Positional Encoder Module.
            use_diffusion (bool): if True, use diffusion in HDA block.
        """
        super().__init__()

        self.input_dim = input_dim
        self.num_layers = num_layers

        self.positional_encoder = PositionalEncoder(
            input_dim, num_heads, pos_encoder_max_value
        )
        self.encoder_layers = nn.ModuleList(
            [
                SeparatorEncoder(
                    input_dim, num_encoder_gla_layers, num_heads, dropout, use_diffusion
                )
                for _ in range(num_layers)
            ]
        )

        self.mhsa = MHSA(input_dim, num_heads, dropout)
        self.ffn = FFN(input_dim, dropout)

        self.att_fusing_layers = nn.ModuleList(
            [TDA(input_dim) for _ in range(self.num_layers)]
        )

        self.decoder_layers = nn.ModuleList(
            [
                SeparatorDecoder(
                    input_dim, num_decoder_gla_layers, num_heads, dropout, use_diffusion
                )
                for _ in range(self.num_layers)
            ]
        )

    def forward(self, fused_embeddings: Tensor):
        """
        Args:
            fused_embeddings (Tensor): tensor with fused audio and video embeddings.
        Returns:
            output (Tensor): taaget audio embeddings tensor.
        """
        alignment = 2**self.num_layers
        input_size = fused_embeddings.shape[-1]
        new_size = (input_size + alignment - 1) // alignment * alignment
        x = F.pad(
            fused_embeddings, (0, new_size - input_size), mode="constant", value=0.0
        )

        min_length = x.shape[-1] // 2**self.num_layers
        pos_embeds = self.positional_encoder(min_length, x.device)

        local_atts = []
        resized_outs = []

        for layer in self.encoder_layers:
            x, residual = layer(x, pos_embeds)
            local_atts.append(residual)
            resized_outs.append(F.adaptive_avg_pool1d(x, min_length))

        global_features = torch.stack(resized_outs, dim=-1).sum(dim=-1)
        global_att = self.ffn(self.mhsa(global_features))

        fused_atts = []
        for local_att, layer in zip(local_atts, self.att_fusing_layers):
            fused_atts.append(layer(local_att, global_att))

        for local_att, layer in zip(fused_atts[::-1], self.decoder_layers[::-1]):
            x = layer(local_att, x, pos_embeds)

        output = x[:, :, :input_size]
        return output
