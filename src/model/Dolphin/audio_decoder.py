from torch import Tensor, nn


class AudioDecoder(nn.Module):
    """
    Implement Audio Decoder Module.
    """

    def __init__(self, input_dim, hidden_dim, kernel_size=16, stride=4):
        """
        Args:
            input_dim (int): number of input channels.
            hidden_dim (int): number of hidden channels.
            kernel_size (int): size of convolution kernel.
            stride (int): size of convolution stride.
        """
        super().__init__()

        self.preprocess_layers = nn.Sequential(
            nn.Linear(input_dim, input_dim * 4),
            nn.GLU(),
            nn.Linear(input_dim * 2, hidden_dim),
        )

        self.decoder = nn.ConvTranspose1d(
            hidden_dim, 1, kernel_size=kernel_size, stride=stride, bias=False
        )

    def forward(self, input: Tensor, output_length: int):
        """
        Args:
            input (Tensor): input tensor of shape (B, input_dim, L).
            output_length (int): length of the output tensor.
        Returns:
            output (Tensor): target audio of shape (B, output_length).
        """
        x = self.preprocess_layers(input.transpose(1, 2)).transpose(1, 2)
        output = self.decoder(x)[:, 0, :output_length]

        return output
