import torch
from torch import nn


class S3Block(nn.Module):
    """Separate encoded audio features using complex-valued masking."""

    def __init__(self, channels, **kwargs):
        """
        Args:
            channels (int): number of audio feature channels; must be even.
        """
        super().__init__()

        if channels % 2 != 0:
            raise ValueError("channels must be even")

        self.channels = channels
        self.mask = nn.Sequential(
            nn.PReLU(),
            nn.Conv2d(self.channels, self.channels, kernel_size=1),
            nn.ReLU(),
        )

    def forward(self, x, mix):
        """
        Args:
            x (Tensor): refined audio features of shape (B, channels, T, F).
            mix (Tensor): encoded mixture of shape (B, channels, T, F).
        Returns:
            Tensor: separated features of shape (B, channels, T, F).
        """
        mask = self.mask(x)
        m_r, m_i = mask.chunk(2, dim=1)
        e_r, e_i = mix.chunk(2, dim=1)

        z_r = m_r * e_r - m_i * e_i
        z_i = m_r * e_i + m_i * e_r
        return torch.cat([z_r, z_i], dim=1)


class AudioDecoder(nn.Module):
    """Decode separated features into audio using a 2D convolution and iSTFT."""

    def __init__(self, n_fft, hop_length, win_length, in_channels, **kwargs):
        """
        Args:
            n_fft (int): FFT size.
            hop_length (int): step between STFT frames, in samples.
            win_length (int): Hann window length, in samples.
            in_channels (int): number of input feature channels.
        """
        super().__init__()

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.in_channels = in_channels

        self.register_buffer("window", torch.hann_window(win_length))
        self.conv = nn.ConvTranspose2d(
            self.in_channels, 2, kernel_size=3, padding=1, bias=False
        )

    def forward(self, x, length):
        """
        Args:
            x (Tensor): separated features of shape (B, in_channels, T, F).
            length (int): output waveform length, in samples.
        Returns:
            Tensor: audio waveforms of shape (B, length).
        """
        x = self.conv(x)
        # Complex construction and FFT use float32 under mixed precision
        if x.dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        x = torch.complex(x[:, 0], x[:, 1])
        x = x.transpose(-1, -2)
        x = torch.istft(
            x,
            window=self.window,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            length=length,
        )
        return x
