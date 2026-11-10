import torch
import torch.nn.functional as F
from sru import SRU
from torch import nn


class AxisRNN(nn.Module):
    """Process one axis using unfold, bidirectional SRU and reconstruction."""

    def __init__(self, d, unfold_kernel, rnn_hidden, rnn_layers):
        """Set feature channels, window size, SRU depth and hidden size per direction."""
        super().__init__()

        self.d = d
        self.unfold_kernel = unfold_kernel
        self.rnn_hidden = rnn_hidden
        self.rnn_layers = rnn_layers

        self.unfold = nn.Unfold(kernel_size=(unfold_kernel, 1), stride=1)
        self.layer_norm = nn.LayerNorm(d * unfold_kernel)

        self.rnn = SRU(
            input_size=d * unfold_kernel,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
        )

        self.deconv = nn.ConvTranspose1d(
            in_channels=rnn_hidden * 2,
            out_channels=d,
            kernel_size=unfold_kernel,
            stride=1,
        )

    def forward(self, x):
        """Map (B, D, S, L) to the same shape, processing L independently per slice S."""
        # x: [B, D, S, L]
        B, D, S, L = x.shape
        residual = x

        x = x.permute(0, 2, 1, 3)  # [B, S, D, L]
        x = x.reshape(B * S, D, L, 1)  # [B*S, D, L, 1]

        x = self.unfold(x)  # [B*S, D*K, N], N = L-K+1
        x = x.permute(2, 0, 1).contiguous()  # [N, B*S, D*K]
        x = self.layer_norm(x)

        x, _ = self.rnn(x)  # [N, B*S, 2*H]
        x = x.permute(1, 2, 0)  # [B*S, 2*H, N]
        x = self.deconv(x)  # [B*S, D, L]

        x = x.reshape(B, S, D, L)  # [B, S, D, L]
        x = x.permute(0, 2, 1, 3)  # [B, D, S, L]
        return x + residual


class TFSelfAttention(nn.Module):
    """Attend across time using the full spectrum of each frame."""

    def __init__(self, channels, n_freqs, num_heads, qk_channels):
        """Set feature channels, frequency bins, head count and Q/K channels per head."""
        super().__init__()
        assert channels % num_heads == 0

        self.d = channels
        self.heads = num_heads
        self.qk_channels = qk_channels

        self.q_proj = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(channels, qk_channels, 1), nn.PReLU())
                for _ in range(num_heads)
            ]
        )
        self.k_proj = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(channels, qk_channels, 1), nn.PReLU())
                for _ in range(num_heads)
            ]
        )
        self.v_proj = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(channels, channels // num_heads, 1), nn.PReLU())
                for _ in range(num_heads)
            ]
        )
        self.q_norm = nn.ModuleList(
            [nn.LayerNorm((qk_channels, n_freqs)) for _ in range(num_heads)]
        )
        self.k_norm = nn.ModuleList(
            [nn.LayerNorm((qk_channels, n_freqs)) for _ in range(num_heads)]
        )
        self.v_norm = nn.ModuleList(
            [nn.LayerNorm((channels // num_heads, n_freqs)) for _ in range(num_heads)]
        )

        self.out_proj = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.PReLU())
        self.out_norm = nn.LayerNorm((channels, n_freqs))

    def proj(self, x, projections, norms):
        """Build embeddings of shape (B, heads, T, projected_channels * F)."""
        return torch.stack(
            [
                norm(projection(x).transpose(1, 2)).flatten(2)
                for projection, norm in zip(projections, norms)
            ],
            dim=1,
        )

    def forward(self, x):
        """Return attended features of shape (B, D, T, F), including the residual."""

        B, D, T, F = x.shape
        q = self.proj(x, self.q_proj, self.q_norm)  # [B, heads, T, E*F]
        k = self.proj(x, self.k_proj, self.k_norm)  # [B, heads, T, E*F]
        v = self.proj(x, self.v_proj, self.v_norm)  # [B, heads, T, D*F/heads]

        scores = (q @ k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)  # [B, heads, T, T]
        w = scores.softmax(dim=-1)  # [B, heads, T, T]
        x_out = w @ v  # [B, heads, T, D*F/heads]

        x_out = x_out.reshape(B, self.heads, T, D // self.heads, F)
        x_out = x_out.permute(0, 1, 3, 2, 4).reshape(B, D, T, F)

        x_out = self.out_proj(x_out)  # [B, D, T, F]
        x_out = self.out_norm(x_out.transpose(1, 2)).transpose(1, 2)
        return x + x_out


class TFARBlock(nn.Module):
    """Reconstruct local features using a gate and global features."""

    def __init__(self, channels, conv_kernel=4):
        """Build three independent depthwise convolution and normalization branches."""
        super().__init__()

        def conv():
            return nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=conv_kernel,
                    padding="same",
                    groups=channels,
                    bias=False,
                ),
                nn.GroupNorm(1, channels),
            )

        self.W1 = conv()
        self.W2 = conv()
        self.W3 = conv()

    def forward(self, m, n):
        """Fuse local m and global n, returning the shape of m: (B, D, T_m, F_m)."""
        # m: [B, D, T_m, F_m] | n: [B, D, T_n, F_n]

        size = m.shape[-2:]

        attn = torch.sigmoid(self.W1(n))
        attn = F.interpolate(attn, size=size, mode="nearest")

        feats = self.W2(m)

        residual = self.W3(n)
        residual = F.interpolate(residual, size=size, mode="nearest")

        return attn * feats + residual


class RTFSBlock(nn.Module):
    """Compress, model and reconstruct time-frequency audio features."""

    def __init__(
        self,
        q,
        hidden_channels,
        audio_channels,
        conv_kernel_size=4,
        unfold_kernel=8,
        rnn_hidden=32,
        rnn_layers=4,
        attention_heads=4,
        attention_qk_channels=4,
        n_freqs=129,
    ):
        """Configure q resolution levels; n_freqs counts input bins before compression."""
        super().__init__()

        self.q = q
        C_a = audio_channels
        d = hidden_channels

        # Compression of time and frequency resolution
        self.gateway = nn.Sequential(
            nn.Conv2d(C_a, C_a, kernel_size=1, groups=C_a),
            nn.PReLU(),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(C_a, d, kernel_size=1),
            nn.GroupNorm(1, d),
            nn.PReLU(),
        )
        self.downsample = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        d,
                        d,
                        kernel_size=conv_kernel_size,
                        stride=1 if i == 0 else 2,
                        padding="same" if i == 0 else (conv_kernel_size - 1) // 2,
                        groups=d,
                    ),
                    nn.GroupNorm(1, d),
                )
                for i in range(q)
            ]
        )

        # Dual-path architecture
        self.rnn_time = AxisRNN(
            d=d,
            unfold_kernel=unfold_kernel,
            rnn_hidden=rnn_hidden,
            rnn_layers=rnn_layers,
        )
        self.rnn_freq = AxisRNN(
            d=d,
            unfold_kernel=unfold_kernel,
            rnn_hidden=rnn_hidden,
            rnn_layers=rnn_layers,
        )

        attention_freqs = n_freqs
        for _ in range(q - 1):
            attention_freqs = (
                attention_freqs + 2 * ((conv_kernel_size - 1) // 2) - conv_kernel_size
            ) // 2 + 1

        self.tf_attention = TFSelfAttention(
            channels=d,
            n_freqs=attention_freqs,
            num_heads=attention_heads,
            qk_channels=attention_qk_channels,
        )

        # Reconstruction of time and frequency resolution
        self.inject = nn.ModuleList([TFARBlock(d, conv_kernel_size) for _ in range(q)])
        self.merge = nn.ModuleList(
            [TFARBlock(d, conv_kernel_size) for _ in range(q - 1)]
        )
        self.out_proj = nn.Conv2d(in_channels=d, out_channels=C_a, kernel_size=1)

    def compression_phase(self, a):
        """Return the residual, q feature scales and pooled global (B, D, Tc, Fc)."""
        # a: [B, C_a, T_a, F]
        residual = self.gateway(a)
        x_enc = self.proj(residual)

        downsampled = [self.downsample[0](x_enc)]
        for i in range(1, self.q):
            downsampled.append(self.downsample[i](downsampled[-1]))

        shape = downsampled[-1].shape[-2:]  # [T_a // 2**(q-1), F // 2**(q-1)]

        a_g = downsampled[-1]

        for x in downsampled[:-1]:
            a_g = a_g + F.adaptive_avg_pool2d(x, shape)

        return residual, downsampled, a_g

    def process(self, x):
        """Apply frequency/time SRUs and attention, preserving (B, D, Tc, Fc)."""
        # x: [B, D, T, F]
        x = self.rnn_freq(x)
        x = self.rnn_time(x.transpose(-2, -1))
        x = x.transpose(-2, -1)
        return self.tf_attention(x)

    def reconstruction_phase(self, x, downsampled):
        """Fuse global features with saved scales and restore (B, D, T_a, F)."""
        # x: [B, D, T, F]
        fused = [self.inject[i](downsampled[i], x) for i in range(self.q)]

        x = fused[-1]
        for i in range(self.q - 2, -1, -1):
            x = self.merge[i](fused[i], x) + downsampled[i]

        return x

    def forward(self, a):
        """Map (B, C_a, T_a, F) to features of the same shape, including the residual."""
        # a: [B, C_a, T_a, F]

        residual, downsampled, x = self.compression_phase(a)
        x = self.process(x)
        x = self.reconstruction_phase(x, downsampled)
        return self.out_proj(x) + residual  # [B, C_a, T_a, F]
