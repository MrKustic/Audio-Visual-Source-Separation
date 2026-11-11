from hydra.utils import instantiate
from transformers import PreTrainedConfig, PreTrainedModel


class RTFSNetConfig(PreTrainedConfig):
    model_type = "rtfsnet"

    def __init__(
        self,
        video_encoder=None,
        audio_encoder=None,
        separation_net=None,
        s3=None,
        audio_decoder=None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.video_encoder = video_encoder
        self.audio_encoder = audio_encoder
        self.separation_net = separation_net
        self.s3 = s3
        self.audio_decoder = audio_decoder


class RTFSNet(PreTrainedModel):
    """
    RTFSNet model for audio-visual speech separation.
    based on this paper: https://arxiv.org/pdf/2309.17189
    """

    config_class = RTFSNetConfig

    def __init__(self, config):
        super().__init__(config)

        self.video_encoder = instantiate(config.video_encoder["model"], _convert_="all")
        self.audio_encoder = instantiate(config.audio_encoder, _convert_="all")
        self.separation_net = instantiate(
            config.separation_net,
            audio_channels=self.audio_encoder.out_channels,
            video_channels=self.video_encoder.out_channels,
            n_freqs=self.audio_encoder.n_fft // 2 + 1,
            _convert_="all",
        )
        self.s3 = instantiate(
            config.s3, channels=self.audio_encoder.out_channels, _convert_="all"
        )
        self.audio_decoder = instantiate(
            config.audio_decoder,
            in_channels=self.audio_encoder.out_channels,
            n_fft=self.audio_encoder.n_fft,
            hop_length=self.audio_encoder.hop_length,
            win_length=self.audio_encoder.win_length,
            _convert_="all",
        )

        self.post_init()

        if not next(self.video_encoder.parameters()).is_meta:
            pretrained = type(self.video_encoder).from_pretrained(
                self.config.video_encoder["name_or_path"]
            )
            self.video_encoder.load_state_dict(pretrained.state_dict())

        if self.config.video_encoder["freeze"]:
            self.video_encoder.requires_grad_(False)
            self.video_encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.config.video_encoder["freeze"]:
            self.video_encoder.requires_grad_(False)
            self.video_encoder.eval()
        return self

    def forward(self, mix_audios, mouth_videos, audio_lengths, **batch):
        """
        Args:
            mix_audios (Tensor): mixture waveforms of shape (B, L_a).
            mouth_videos (Tensor): normalized mouth videos of shape (B, S, L_v, H, W).
            audio_lengths (Tensor): valid waveform lengths before padding, shaped (B,).
        Returns:
            dict: predicted source waveforms under 'pred_sources', shaped
                (B, S, max(audio_lengths)); metrics crop padding per example.
        """
        B, S, L_v, H, W = mouth_videos.shape
        length = audio_lengths.max().item()

        audio_features = self.audio_encoder(mix_audios)  # [B, C_a, T_a, F]
        audio_features = audio_features.repeat_interleave(
            S, dim=0
        )  # [B*S, C_a, T_a, F]

        mouth_videos = mouth_videos.reshape(B * S, 1, L_v, H, W)
        video_features = self.video_encoder(mouth_videos).transpose(1, 2)
        # video_features: [B*S, C_v, T_v]

        refined = self.separation_net(audio_features, video_features)
        separated = self.s3(refined, audio_features)
        predictions = self.audio_decoder(separated, length=length)
        predictions = predictions.reshape(B, S, length)

        return {"pred_sources": predictions}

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
