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


class Heat1d(nn.Module):
    """
    Implement adopted Heat Diffusion Attention Block.
    """

    def __init__(self, input_dim):
        """
        Args:
            input_dim (int): number of input channels.
        """
        super().__init__()

        self.in_dw_conv = nn.Conv1d(
            input_dim, input_dim, kernel_size=3, padding=1, groups=input_dim
        )
        self.expand_conv = nn.Conv1d(
            input_dim, input_dim * 2, kernel_size=3, padding=1, groups=input_dim
        )

        self.k = nn.Parameter(torch.ones(input_dim, dtype=torch.float32))

        self.layer_norm = nn.LayerNorm(input_dim)
        self.out_dw_conv = nn.Conv1d(
            input_dim, input_dim, kernel_size=3, padding=1, groups=input_dim
        )

    def forward(self, input: Tensor):
        """
        Args:
            input (Tensor): input tensor of shape (B, input_dim, L).
        Returns:
            output (Tensor): output tensor of shape (B, input_dim, L).
        """
        x = self.in_dw_conv(input)
        x = self.expand_conv(x)

        u = x[:, ::2]
        z = x[:, 1::2]

        L = input.shape[-1]

        with torch.autocast(device_type=u.device.type, enabled=False):
            dtype = torch.float32

            dct_u = DCT.dct(u.to(dtype=dtype))
            freq = torch.arange(L, dtype=dtype, device=dct_u.device)
            k = self.k.to(dtype=dtype).unsqueeze(1)
            d = torch.exp(-((torch.pi * freq / L) ** 2) * k)
            f = DCT.idct(dct_u * d)

        f = self.layer_norm(f.transpose(1, 2)).transpose(1, 2)

        f = f * F.silu(z)
        output = self.out_dw_conv(f)

        return output


class TDA(nn.Module):
    """
    Implement adopted Top-Down Attention Block.
    Fuse global and local attention tensors.
    """

    def __init__(self, input_dim, norm="global_layer_norm"):
        """
        Args:
            input_dim (int): number of input channels.
            norm (str): name of the normalization layer. Should be 'global_layer_norm' or 'batch_norm'.
        """
        super().__init__()

        assert norm in ["global_layer_norm", "batch_norm"]

        norm_layer = (
            lambda dim: nn.GroupNorm(1, dim)
            if norm == "global_layer_norm"
            else nn.BatchNorm1d(dim)
        )

        self.global_embeds = nn.Sequential(Heat1d(input_dim), norm_layer(input_dim))

        self.local_embeds = nn.Sequential(Heat1d(input_dim), norm_layer(input_dim))

        self.global_gate = nn.Sequential(Heat1d(input_dim), norm_layer(input_dim))
        self.sigmoid = nn.Sigmoid()

    def forward(self, local_att: Tensor, global_att: Tensor):
        """
        Args:
            local_att (Tensor): local attention tensor of shape (B, input_dim, L_loc)
            global_att (Tensor): global attention tensor of shape (B, input_dim, L_glob)
        Returns:
            output (Tensor): fused attentions tensor of shape (B, input_dim, L_loc)
        """
        output_time_dim = local_att.shape[-1]

        sigma = self.sigmoid(self.global_gate(global_att))
        sigma = F.interpolate(sigma, size=output_time_dim)

        tau = F.interpolate(self.global_embeds(global_att), size=output_time_dim)

        local_att = self.local_embeds(local_att)
        output = local_att * sigma + tau

        return output
