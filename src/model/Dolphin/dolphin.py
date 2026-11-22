import torch
from huggingface_hub.dataclasses import strict
from torch import Tensor, nn
from transformers import PreTrainedConfig, PreTrainedModel

from src.model.Dolphin.audio_decoder import AudioDecoder
from src.model.Dolphin.audio_encoder import AudioEncoder
from src.model.Dolphin.avf import AudioVisualFusion
from src.model.Dolphin.separator import Separator
from src.model.Dolphin.video_preprocess import VideoFeaturesPreprocessor
from src.model.video_encoder.lipreading_model import LipreadingConfig, LipreadingModel


@strict(accept_kwargs=True)
class DolphinConfig(PreTrainedConfig):
    """
    Config for the Dolphin Model.

    Attributes:
        model_type (str): type of the model.
        enc_dec_kernel_size (int): audio encoder and audio decoder convolutions kernel size.
        enc_dec_stride (int): Audio Encoder and Audio Decoder convolutions stride.
        audio_encoder_hidden_dim (int): number of hidden channels in Audio Encoder module.
        audio_hidden_dim (int): number of channels in hidden audio representation.
        video_hidden_dim (int): number of channels in hidden video representation.
        video_preproc_ga_hidden_dim (int | None): number of hidden channels in the Global Attention block in the Video Preprocessor Module.
        If None, the video_hidden_dim value is used.
        video_preproc_num_layers (int): number of layers in the Video Preprocessor Module.
        video_preproc_dropout (float): probability for the dropout layers in the Video Preprocessor Module.
        avf_num_subfeatures (int): number of subfeatures to split video_embeddings in the Audio Visual Fusion Module into.
        sep_num_heads (int): number of heads in the Separator Multi-Head Self Attention Module.
        sep_num_layers (int): number of layers in The Separator Module.
        sep_num_enc_gla_layers (int): number of Global-Local Attention layers in each Encoder Block in the Separator Module.
        sep_num_dec_gla_layers (int): number of Global-Local Attention layers in each Decoder Block in the Separator Module.
        sep_dropout (float): probability for the dropout layers in the Separator Module.
        sep_pos_encoder_max_value (int): maximum distinguishable difference in indices for the Positional Encoder Module in the Separator Module.
        sep_use_diffusion (bool): if True, use diffusion in HDA layers in true Separator Module.
        audio_decoder_hidden_dim (int): number of hidden channels in the Audio Decoder Module.
        freeze_video_encoder (bool): if True, freeze Video Encoder Module weights.
        video_encoder_name_or_path: name of Hugging Face repo or local path to load Video Encoder Module weights from.
    """

    model_type = "dolphin"

    enc_dec_kernel_size: int = 16
    enc_dec_stride: int = 4
    audio_encoder_hidden_dim: int = 256
    audio_hidden_dim: int = 128

    video_hidden_dim: int = 64
    video_preproc_ga_hidden_dim: int | None = None
    video_preproc_num_layers: int = 3
    video_preproc_dropout: float = 0.1

    avf_num_subfeatures: int = 1

    sep_num_heads: int = 8
    sep_num_layers: int = 4
    sep_num_enc_gla_layers: int = 2
    sep_num_dec_gla_layers: int = 3
    sep_dropout: float = 0.05
    sep_pos_encoder_max_value: int = 2000
    sep_use_diffusion: bool = True

    audio_decoder_hidden_dim: int = 256

    freeze_video_encoder: bool = True
    video_encoder_name_or_path: str = "dla-project/lipreading"


class Dolphin(PreTrainedModel):
    """
    Implement adopted Dolphin Model for AVSS task.
    Based on the paper: https://arxiv.org/pdf/2509.23610
    """

    config_class = DolphinConfig

    @torch.no_grad()
    def _init_weights(self, module):
        """
        Initialize parameters weights with default pytorch values.
        Args:
            module (nn.Module): module.
        """
        if isinstance(
            module,
            (
                nn.Linear,
                nn.Conv1d,
                nn.Conv2d,
                nn.Conv3d,
                nn.ConvTranspose1d,
                nn.ConvTranspose2d,
            ),
        ):
            module.reset_parameters()
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.Embedding, nn.LayerNorm, nn.GroupNorm, nn.PReLU)):
            module.reset_parameters()
        elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            super()._init_weights(module)

    def __init__(self, config, **kwargs):
        """
        Args:
            config (DolphinConfig): configuration.
        """
        super().__init__(config, **kwargs)

        self.audio_encoder = AudioEncoder(
            hidden_dim=self.config.audio_encoder_hidden_dim,
            output_dim=self.config.audio_hidden_dim,
            kernel_size=self.config.enc_dec_kernel_size,
            stride=self.config.enc_dec_stride,
        )

        video_encoder_config = LipreadingConfig()
        self.video_encoder = LipreadingModel(video_encoder_config)

        self.video_preprocessor = VideoFeaturesPreprocessor(
            input_dim=self.video_encoder.out_channels,
            output_dim=self.config.video_hidden_dim,
            ga_hidden_dim=self.config.video_preproc_ga_hidden_dim,
            num_layers=self.config.video_preproc_num_layers,
            dropout=self.config.video_preproc_dropout,
        )

        self.audio_visual_fusion = AudioVisualFusion(
            audio_dim=self.config.audio_hidden_dim,
            video_dim=self.config.video_hidden_dim,
            n_subfeatures=self.config.avf_num_subfeatures,
        )

        self.separator = Separator(
            input_dim=self.config.audio_hidden_dim,
            num_heads=self.config.sep_num_heads,
            num_layers=self.config.sep_num_layers,
            num_encoder_gla_layers=self.config.sep_num_enc_gla_layers,
            num_decoder_gla_layers=self.config.sep_num_dec_gla_layers,
            dropout=self.config.sep_dropout,
            pos_encoder_max_value=self.config.sep_pos_encoder_max_value,
            use_diffusion=self.config.sep_use_diffusion,
        )

        self.audio_decoder = AudioDecoder(
            input_dim=self.config.audio_hidden_dim,
            hidden_dim=self.config.audio_decoder_hidden_dim,
            kernel_size=self.config.enc_dec_kernel_size,
            stride=self.config.enc_dec_stride,
        )

        self.post_init()

        if not next(self.video_encoder.parameters()).is_meta:
            pretrained = type(self.video_encoder).from_pretrained(
                self.config.video_encoder_name_or_path
            )
            self.video_encoder.load_state_dict(pretrained.state_dict())

        if config.freeze_video_encoder:
            self.video_encoder.requires_grad_(False)
            self.video_encoder.eval()

    def forward(self, mix_audios: Tensor, mouth_videos: Tensor, **batch):
        """
        Args:
            mix_audios (Tensor): audio mixtures of shape (B, L).
            mouth_videos (Tensor): grayscale mouth frames of shape (B, S, T, H, W).
        Returns:
            output (dict): output dict containing predicted audios of shape (B, S, L).
        """
        batch_size, audio_length = mix_audios.shape
        num_speakers = mouth_videos.shape[1]

        audio_embeddings = self.audio_encoder(mix_audios).repeat_interleave(
            num_speakers, dim=0
        )

        mouth_videos = mouth_videos.flatten(end_dim=1).unsqueeze(1)
        raw_video_embeddings = self.video_encoder(mouth_videos).transpose(1, 2)
        video_embeddings = self.video_preprocessor(raw_video_embeddings)

        fused_embeddings = self.audio_visual_fusion(audio_embeddings, video_embeddings)
        encoded_target_audio = self.separator(fused_embeddings)
        pred_sources = self.audio_decoder(encoded_target_audio, audio_length)

        pred_sources = pred_sources.unflatten(dim=0, sizes=(batch_size, num_speakers))

        return {"pred_sources": pred_sources}

    def train(self, mode: bool = True):
        """
        Set the module in training mode.
        Args:
            mode (bool): whether to set training mode (True) or evaluation mode (False).
        Returns:
            module (nn.Module): self.
        """
        super().train(mode)
        if self.config.freeze_video_encoder:
            self.video_encoder.requires_grad_(False)
            self.video_encoder.eval()
        return self

    def __str__(self):
        """
        Model prints with the number of parameters.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
