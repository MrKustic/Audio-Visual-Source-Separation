import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.model.Dolphin.utils import TDA, Conv1dBlock


class PreprocessorGlobalAttention(nn.Module):
    """
    Global Attention Block of VideoFeaturesPreprocessor Module.
    """

    def __init__(self, input_dim, hidden_dim, dropout):
        """
        Args:
            input_dim (int): number of input channels.
            hidden_dim (int): number of hidden channels.
            dropout (float): probability for the dropout layers.
        """
        super().__init__()

        self.layers = nn.Sequential(
            Conv1dBlock(
                input_dim,
                hidden_dim,
                bias=False,
                norm="global_layer_norm",
                activation=None,
            ),
            Conv1dBlock(
                hidden_dim,
                hidden_dim,
                kernel_size=5,
                padding=2,
                groups=hidden_dim,
                activation=nn.ReLU,
            ),
            nn.Dropout(dropout),
            Conv1dBlock(
                hidden_dim,
                input_dim,
                bias=False,
                norm="global_layer_norm",
                activation=None,
            ),
            nn.Dropout(dropout),
        )

    def forward(self, input: Tensor):
        """
        Args:
            input (Tensor): input tensor of shape (B, input_dim, L).
        Returns:
            output (Tensor): output tensor of shape (B, input_dim, L).
        """
        return self.layers(input)


class VideoFeaturesPreprocessor(nn.Module):
    """
    Preprocesses raw video emebeddings.
    """

    def __init__(
        self, input_dim, output_dim, ga_hidden_dim=None, num_layers=3, dropout=0.1
    ):
        """
        Args:
            input_dim (int): length of the input embedding vectors.
            output_dim (int): length of the output embedding vectors.
            ga_hidden_dim (int | None): length of the hidden embeddings in Global Attention Module.
            If None, the output_dim value is used.
            num_layers (int): number of the layers.
            dropout (float): probability for the dropout layers.
        """
        super().__init__()

        self.features_projector = Conv1dBlock(
            input_dim, output_dim, kernel_size=3, stride=1, padding=1, norm="batch_norm"
        )
        self.channels_mixing = Conv1dBlock(output_dim, output_dim, norm="batch_norm")

        self.num_layers = num_layers
        self.encoder_layers = nn.ModuleList(
            [
                Conv1dBlock(
                    output_dim,
                    output_dim,
                    kernel_size=5,
                    stride=1 if layer_idx == 0 else 2,
                    padding=2,
                    groups=output_dim,
                    norm="batch_norm",
                    activation=None,
                )
                for layer_idx in range(num_layers)
            ]
        )

        ga_hidden_dim = output_dim if ga_hidden_dim is None else ga_hidden_dim

        self.global_attention = PreprocessorGlobalAttention(
            output_dim, ga_hidden_dim, dropout
        )

        self.att_fusing_layers = nn.ModuleList(
            [TDA(output_dim, "batch_norm") for _ in range(num_layers)]
        )

        self.decoder_layers = nn.ModuleList(
            [TDA(output_dim, "batch_norm") for _ in range(num_layers - 1)]
        )

        self.out_conv = nn.Conv1d(output_dim, output_dim, kernel_size=1)

    def forward(self, video_embeds: Tensor):
        """
        Args:
            video_embeds (Tensor): video embeddings tensor of shape (B, input_dim, L).
        Returns:
            output (Tensor): preprocessed video embeddings tensor of shape (B, output_dim, L).
        """
        input_residual = self.features_projector(video_embeds)
        x = self.channels_mixing(input_residual)

        downsample_rate = 2 ** (self.num_layers - 1)
        ga_feature_size = (x.shape[-1] + downsample_rate - 1) // downsample_rate

        features = []
        local_atts = []
        for layer in self.encoder_layers:
            x = layer(x)
            local_atts.append(x)
            features.append(F.adaptive_avg_pool1d(x, ga_feature_size))

        global_att = self.global_attention(torch.stack(features).sum(dim=0))

        fused_attentions = []
        for local_att, layer in zip(local_atts, self.att_fusing_layers):
            fused_attentions.append(layer(local_att, global_att))

        d = fused_attentions[-1]
        for fused, layer in zip(fused_attentions[-2::-1], self.decoder_layers[::-1]):
            d = layer(fused, d)

        output = self.out_conv(d) + input_residual
        return output
