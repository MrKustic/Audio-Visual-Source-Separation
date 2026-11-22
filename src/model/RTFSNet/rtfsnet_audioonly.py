import torch
from hydra.utils import instantiate
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel


class RTFSNetAudioOnlyConfig(PreTrainedConfig):
    model_type = "rtfsnet_audioonly"

    def __init__(
        self,
        audio_encoder=None,
        separation_net=None,
        s3=None,
        audio_decoder=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.audio_encoder = audio_encoder
        self.separation_net = separation_net
        self.s3 = s3
        self.audio_decoder = audio_decoder


class AudioOnlyS3Block(nn.Module):
    """Predict source-specific complex masks from shared mixture features."""

    def __init__(self, channels, num_sources=2):
        super().__init__()
        if channels % 2:
            raise ValueError("channels must be even for complex masking")
        if num_sources < 1:
            raise ValueError("num_sources must be positive")
        self.num_sources = num_sources
        self.mask = nn.Sequential(
            nn.PReLU(),
            nn.Conv2d(channels, num_sources * channels, kernel_size=1),
            nn.ReLU(),
        )

    def forward(self, x, mix):
        """Return separated features [B, S, C, T, F] from x/mix [B, C, T, F]."""
        B, C, T, F = mix.shape
        masks = self.mask(x).reshape(B, self.num_sources, C, T, F)
        m_r, m_i = masks.chunk(2, dim=2)
        e_r, e_i = mix.unsqueeze(1).chunk(2, dim=2)
        return torch.cat([m_r * e_r - m_i * e_i, m_r * e_i + m_i * e_r], dim=2)


class RTFSNetAudioOnly(PreTrainedModel):
    """Separate a mixture using shared RTFS processing and source-specific masks."""

    config_class = RTFSNetAudioOnlyConfig

    def __init__(self, config):
        super().__init__(config)
        self.audio_encoder = instantiate(config.audio_encoder, _convert_="all")
        self.separation_net = instantiate(
            config.separation_net,
            audio_channels=self.audio_encoder.out_channels,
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

    def forward(self, mix_audios, audio_lengths, **batch):
        """Return pred_sources [B, S, max(audio_lengths)] for PIT training.

        mix_audios contains padded mono mixtures [B, L]; audio_lengths [B]
        stores their valid lengths. Output source order is unconstrained.
        """
        length = int(audio_lengths.max().item())
        mixture = self.audio_encoder(mix_audios)  # [B, C, T, F]
        refined = self.separation_net(mixture)
        separated = self.s3(refined, mixture)  # [B, S, C, T, F]
        B, S, C, T, F = separated.shape
        separated = separated.reshape(B * S, C, T, F)
        predictions = self.audio_decoder(separated, length=length)
        return {"pred_sources": predictions.reshape(B, S, length)}
