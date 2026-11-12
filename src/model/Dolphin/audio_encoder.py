import torch.nn.functional as F
from torch import Tensor, nn


class AudioEncoder(nn.Module):
    """
    Implement Audio Encoder Module.
    """

    def __init__(self, hidden_dim, output_dim, kernel_size=16, stride=4):
        """
        Args:
            hidden_dim (int): size of hidden embeddings vectors.
            output_dim (int): size of embedding vectors.
            kernel_size (int): size of convolution kernel.
            stride (int): convolution stride.
        """
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride
        self.layers = nn.Sequential(
            nn.Conv1d(
                1, hidden_dim, kernel_size=kernel_size, stride=stride, bias=False
            ),
            nn.GELU(),
            nn.GroupNorm(1, hidden_dim),
            nn.Conv1d(hidden_dim, output_dim, kernel_size=1, bias=False),
        )

    def forward(self, audio: Tensor):
        """
        Args:
            audio (Tensor): audio tensor of shape (B, L_a)
        Returns:
            x (Tensor): audio embeddings tensor of shape (B, output_dim, T_a)
        """
        input_length = audio.shape[-1]
        padded_length = self.kernel_size + self.stride * (
            (max(input_length - self.kernel_size, 0) + self.stride - 1) // self.stride
        )
        x = F.pad(audio, (0, padded_length - input_length))

        x = x.unsqueeze(1)
        x = self.layers(x)

        return x
