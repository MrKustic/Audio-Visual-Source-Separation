import torch.nn.functional as F
from torch import Tensor, nn


class Conv1dBlock(nn.Module):
    """
    Basic convolution block. It sequentially applies Conv1d, normalization and activation.
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        kernel_size=1,
        stride=1,
        padding=0,
        groups=1,
        bias=True,
        norm=None,
        activation: type[nn.Module] | None = nn.PReLU,
    ):
        """
        Args:
            input_dim (int): number of input channels.
            output_dim (int): number of output channels.
            kernel_size (int): size of the convolution kernel.
            stride (int): stride of the convolution.
            padding (int): padding of the convolution.
            groups (int): groups value of the convolution.
            bias (bool): if True, enable convolution bias parameters.
            norm (str | None): name of the normalization layer.
            If value is not None, it should be 'batch_norm', 'global_layer_norm' or 'layer_norm'.
            If value is None, normalization does not apply.
            activation (nn.Module | None): activation layer. If value is None, activation does not apply.
        """
        super().__init__()

        self.conv = nn.Conv1d(
            input_dim,
            output_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
        )

        self.norm = norm
        if norm is None:
            self.norm_layer = None
        elif norm == "batch_norm":
            self.norm_layer = nn.BatchNorm1d(output_dim)
        elif norm == "global_layer_norm":
            self.norm_layer = nn.GroupNorm(1, output_dim)
        elif norm == "layer_norm":
            self.norm_layer = nn.LayerNorm(output_dim)
        else:
            raise NotImplementedError()

        self.activation = None if activation is None else activation()

    def forward(self, input: Tensor):
        """
        Args:
            input (Tensor): input tensor of shape (B, input_dim, L_in)
        Returns:
            output (Tensor): output tensor of shape (B, output_dim, L_out)
        """
        x = self.conv(input)
        if self.norm_layer is not None:
            if self.norm == "layer_norm":
                x = self.norm_layer(x.transpose(1, 2)).transpose(1, 2)
            else:
                x = self.norm_layer(x)
        output = x if self.activation is None else self.activation(x)

        return output
