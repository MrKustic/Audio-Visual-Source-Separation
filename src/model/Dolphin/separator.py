from torch import Tensor, nn

from src.model.Dolphin.gla import GLA
from src.model.Dolphin.utils import TDA, Conv1dBlock


class SeparatorEncoder(nn.Module):
    """
    Implement Encoder Layer for the Separator Module.
    """

    def __init__(self, input_dim, num_gla_layers, num_heads, dropout):
        """
        Args:
            input_dim (int): number of input channels.
            num_gla_layers (int): number of the GLA layers.
            num_heads (int): number of heads.
            dropout (float): probability for the dropout layer.
        """
        super().__init__()

        self.gla_layers = nn.ModuleList(
            [GLA(input_dim, num_heads, dropout) for _ in range(num_gla_layers)]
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

    def __init__(self, input_dim, num_gla_layers, num_heads, dropout):
        """
        Args:
            input_dim (int): number of input channels.
            num_gla_layers (int): number of the GLA layers.
            num_heads (int): number of heads.
            dropout (float): probability for the dropout layer.
        """
        super().__init__()

        self.fusing_layer = TDA(input_dim)
        self.gla_layers = nn.ModuleList(
            [GLA(input_dim, num_heads, dropout) for _ in range(num_gla_layers)]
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
