from hydra.utils import instantiate
from torch import nn


class SeparationNet(nn.Module):
    """Fuse audio and target-video features, then refine the audio recurrently."""

    def __init__(
        self,
        rtfs,
        vp,
        caf,
        audio_channels,
        video_channels,
        n_freqs,
        ap=None,
        num_iterations=4,
    ):
        """Build configured blocks; ap=None reuses RTFS for the first iteration."""
        super().__init__()
        self.num_iterations = num_iterations
        self.rtfs = instantiate(
            rtfs,
            audio_channels=audio_channels,
            n_freqs=n_freqs,
            _convert_="all",
        )
        self.ap = instantiate(
            ap,
            audio_channels=audio_channels,
            n_freqs=n_freqs,
            _convert_="all",
        )
        self.vp = instantiate(vp, video_channels=video_channels, _convert_="all")
        self.caf = instantiate(
            caf, ca=audio_channels, cv=video_channels, _convert_="all"
        )

    def forward(self, audio, video):
        """Map audio (B, Ca, Ta, F) and video (B, Cv, Tv) to (B, Ca, Ta, F)."""
        residual = audio
        ap = self.rtfs if self.ap is None else self.ap
        audio = ap(audio)
        video = self.vp(video)
        mix = self.caf(audio, video)

        for _ in range(self.num_iterations - 1):
            mix = self.rtfs(mix + residual)

        return mix


class AudioOnlySeparationNet(nn.Module):
    """Refine audio recurrently without video processing or fusion."""

    def __init__(
        self,
        rtfs,
        audio_channels,
        n_freqs,
        ap=None,
        num_iterations=4,
    ):
        """Build configured blocks; ap=None reuses RTFS for the first iteration."""
        super().__init__()
        self.num_iterations = num_iterations
        self.rtfs = instantiate(
            rtfs,
            audio_channels=audio_channels,
            n_freqs=n_freqs,
            _convert_="all",
        )
        self.ap = instantiate(
            ap,
            audio_channels=audio_channels,
            n_freqs=n_freqs,
            _convert_="all",
        )

    def forward(self, audio):
        """Map audio (B, Ca, Ta, F) to refined features of the same shape."""
        residual = audio
        ap = self.rtfs if self.ap is None else self.ap
        audio = ap(audio)
        mix = audio

        for _ in range(self.num_iterations - 1):
            mix = self.rtfs(mix + residual)

        return mix
