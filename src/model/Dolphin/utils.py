import math

import torch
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


class DCT(nn.Module):
    """
    Implement Discrete Cosine Transform (type II and III).
    """

    @staticmethod
    def dct(input: Tensor):
        """
        Apply DCT-II with orthogonal normalization along last dimension.
        Args:
            input (Tensor): input tensor.
        Returns:
            output (Tensor): transformed input tensor of the same shape.
        """
        x_shape = input.shape
        fft_len = input.shape[-1]
        x = input.contiguous().view(-1, fft_len)
        x = torch.cat([x[:, ::2], x[:, 1::2].flip(dims=[1])], dim=1)

        dft = torch.view_as_real(torch.fft.fft(x))
        k = (
            -math.pi
            * torch.arange(fft_len, dtype=x.dtype, device=x.device)
            / (2 * fft_len)
        )
        cosk = torch.cos(k)
        sink = torch.sin(k)

        dct = cosk * dft[:, :, 0] - sink * dft[:, :, 1]
        dct[:, 0] /= math.sqrt(fft_len)
        dct[:, 1:] /= math.sqrt(fft_len / 2)

        return dct.view(x_shape)

    @staticmethod
    def idct(input: Tensor):
        """
        Apply inverse transform of DCT-II with orthogonal normalization (scaled DCT-III).
        Args:
            input (Tensor): input tensor.
        Returns:
            output (Tensor): transformed input tensor of the same shape.
        """
        x_shape = input.shape
        fft_len = input.shape[-1]
        dct_real = input.contiguous().view(-1, fft_len).clone()

        dct_real[:, 1:] *= math.sqrt(fft_len / 2)
        dct_real[:, 0] *= math.sqrt(fft_len)

        dct_imag = torch.hstack(
            (
                torch.zeros(
                    (dct_real.shape[0], 1), dtype=input.dtype, device=input.device
                ),
                -dct_real[:, 1:].flip(dims=[1]),
            )
        )

        k = (
            -math.pi
            * torch.arange(fft_len, dtype=input.dtype, device=input.device)
            / (2 * fft_len)
        )
        cosk = torch.cos(k)
        sink = torch.sin(k)

        dft_real = dct_real * cosk + dct_imag * sink
        dft_imag = dct_imag * cosk - dct_real * sink
        dft = torch.view_as_complex(torch.stack([dft_real, dft_imag], dim=2))

        fft_inv = torch.fft.irfft(dft, n=fft_len)
        output = torch.zeros_like(fft_inv)
        output[:, ::2] = fft_inv[:, : (fft_len + 1) // 2]
        output[:, 1::2] = fft_inv[:, (fft_len + 1) // 2 :: 1].flip(dims=[-1])
        return output.view(x_shape)
