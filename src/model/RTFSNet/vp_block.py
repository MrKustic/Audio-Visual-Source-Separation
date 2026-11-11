import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import StochasticDepth

from src.model.RTFSNet.modules import TFARBlock, reconstruct_scales


class PositionalEncoding(nn.Module):
    """Add sinusoidal positions to features of shape (B, T, C)."""

    def __init__(self, channels, max_length=10000):
        super().__init__()
        pos = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        freqs = torch.exp(
            torch.arange(0, channels, 2, dtype=torch.float32)
            * (-torch.log(torch.tensor(10000.0)) / channels)
        )
        angles = pos * freqs
        enc = torch.zeros(max_length, channels)
        enc[:, 0::2] = angles.sin()
        enc[:, 1::2] = angles[:, : channels // 2].cos()
        self.register_buffer("pe", enc.unsqueeze(0))

    def forward(self, x):
        """Return features with positions added, preserving (B, T, C)."""
        return x + self.pe[:, : x.shape[1]]


class VideoAttention(nn.Module):
    """Model temporal features with positional encoding, MHSA and a convolutional FFN."""

    def __init__(self, channels, num_heads, ffn_channels, conv_kernel=3, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.mhsa = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(channels)
        self.drop_path = StochasticDepth(dropout, mode="row")

        self.position_encoding = PositionalEncoding(channels)

        self.ffn_encoder = nn.Sequential(
            nn.Conv1d(channels, ffn_channels, 1, bias=False),
            nn.GroupNorm(1, ffn_channels),
        )
        self.ffn_refiner = nn.Sequential(
            nn.Conv1d(
                ffn_channels,
                ffn_channels,
                conv_kernel,
                padding="same",
                groups=ffn_channels,
            ),
            nn.ReLU(),
        )
        self.ffn_decoder = nn.Sequential(
            nn.Conv1d(ffn_channels, channels, 1, bias=False),
            nn.GroupNorm(1, channels),
        )
        self.ffn_drop_path = StochasticDepth(dropout, mode="row")

    def forward(self, x):
        """Return temporal features of shape (B, D, T), including residuals."""
        residual = x
        x = self.norm1(x.transpose(1, 2))
        x = self.position_encoding(x)
        attn, _ = self.mhsa(x, x, x, need_weights=False)
        x = self.norm2(x + self.dropout(attn))
        x = residual + self.drop_path(x.transpose(1, 2))

        residual = x
        x = self.ffn_encoder(x)
        x = self.ffn_drop_path(self.ffn_refiner(x))
        x = self.ffn_decoder(x)
        return residual + self.ffn_drop_path(x)


class VPBlock(nn.Module):
    """Compress, model and reconstruct lipreading features along time."""

    def __init__(
        self,
        q=4,
        hidden_channels=64,
        video_channels=512,
        conv_kernel_size=3,
        attention_heads=8,
        ffn_channels=128,
        dropout=0.1,
    ):
        """Configure q temporal scales and the hidden MHSA/FFN dimensions."""
        super().__init__()
        self.q = q
        C_v = video_channels
        d = hidden_channels

        self.gateway = nn.Sequential(
            nn.Conv1d(C_v, C_v, kernel_size=1, groups=C_v),
            nn.PReLU(),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(C_v, d, kernel_size=1),
            nn.BatchNorm1d(d),
            nn.PReLU(),
        )
        self.downsample = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        d,
                        d,
                        kernel_size=conv_kernel_size,
                        stride=1 if i == 0 else 2,
                        padding="same" if i == 0 else (conv_kernel_size - 1) // 2,
                        groups=d,
                    ),
                    nn.BatchNorm1d(d),
                )
                for i in range(q)
            ]
        )
        self.attention = VideoAttention(
            channels=d,
            num_heads=attention_heads,
            ffn_channels=ffn_channels,
            conv_kernel=conv_kernel_size,
            dropout=dropout,
        )
        self.inject = nn.ModuleList(
            [TFARBlock(d, conv_kernel_size, is2d=False) for _ in range(q)]
        )
        self.merge = nn.ModuleList(
            [TFARBlock(d, conv_kernel_size, is2d=False) for _ in range(q - 1)]
        )
        self.out_proj = nn.Conv1d(in_channels=d, out_channels=C_v, kernel_size=1)

    def compression_phase(self, x):
        """Return the residual, q temporal scales and pooled global (B, D, Tc)."""
        # v: [B, Cv, Tv]
        residual = self.gateway(x)
        x_enc = self.proj(residual)

        downsampled = [self.downsample[0](x_enc)]
        for i in range(1, self.q):
            downsampled.append(self.downsample[i](downsampled[-1]))

        shape = downsampled[-1].shape[-1]

        v_g = downsampled[-1]

        for x in downsampled[:-1]:
            v_g = v_g + F.adaptive_avg_pool1d(x, shape)

        return residual, downsampled, v_g

    def process(self, x):
        """Apply temporal attention and FFN, preserving (B, D, Tc)."""
        return self.attention(x)

    def reconstruction_phase(self, x, downsampled):
        """Restore the original temporal resolution using the saved scales."""
        return reconstruct_scales(x, downsampled, self.inject, self.merge)

    def forward(self, x):
        """Map lipreading features (B, Cv, Tv) to features of the same shape."""
        residual, downsampled, x = self.compression_phase(x)
        x = self.process(x)
        x = self.reconstruction_phase(x, downsampled)
        return self.out_proj(x) + residual  #
