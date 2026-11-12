import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.model.Dolphin.utils import Conv1dBlock


class AudioVisualFusion(nn.Module):
    """
    Audio-Visual Fusion Module for Dolphin Model.
    Fuses visual and audio embeddings to create a unified representation.
    """

    def __init__(self, audio_dim, video_dim, n_subfeatures=1):
        """
        Args:
            audio_dim (int): number of audio channels.
            video_dim (int): size of video channels.
            n_subfeatures (int): number of subfeatures to split video_embeddings into.
        """
        super().__init__()
        self.audio_dim = audio_dim
        self.n_subfeatures = n_subfeatures

        self.resize_video_embed = Conv1dBlock(
            video_dim, audio_dim, norm="global_layer_norm"
        )
        self.audio_depth_conv1 = Conv1dBlock(
            audio_dim,
            audio_dim,
            groups=audio_dim,
            norm="global_layer_norm",
        )

        self.expand_video_embed = Conv1dBlock(
            video_dim,
            n_subfeatures * audio_dim,
            groups=video_dim,
            norm="global_layer_norm",
        )
        self.audio_depth_conv2 = Conv1dBlock(
            audio_dim,
            audio_dim,
            groups=audio_dim,
            norm="global_layer_norm",
        )

    def forward(self, audio_embeddings: Tensor, video_embeddings: Tensor):
        """
        Args:
            audio_embeddings (Tensor): audio embeddings tensor of shape (B, audio_dim, T_audio)
            video_embeddings (Tensor): video embeddings tesnor of shape (B, video_dim, T_video)
        Returns:
            output (Tensor): fused embeddings of shape (B, audio_dim, T_audio)
        """
        audio_timestamp_count = audio_embeddings.shape[2]

        # video-guided gated fusion
        resized_video_embeds = self.resize_video_embed(video_embeddings)
        resized_video_embeds = F.interpolate(
            resized_video_embeds, size=audio_timestamp_count
        )
        audio_embeds1 = self.audio_depth_conv1(audio_embeddings)
        f1 = audio_embeds1 * resized_video_embeds

        # multi-visual-space attention fusion
        expanded_video_embeds = self.expand_video_embed(video_embeddings)
        mean_video_embeds = torch.unflatten(
            expanded_video_embeds,
            dim=1,
            sizes=(self.audio_dim, self.n_subfeatures),
        ).mean(dim=2)
        mean_video_embeds = F.interpolate(
            F.softmax(mean_video_embeds, dim=-1), size=audio_timestamp_count
        )
        audio_embeds2 = self.audio_depth_conv2(audio_embeddings)
        f2 = audio_embeds2 * mean_video_embeds

        output = f1 + f2
        return output
