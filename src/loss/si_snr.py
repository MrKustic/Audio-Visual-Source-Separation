import torch
from torch import nn

from src.metrics.utils import align_sources, si_snr


class SISNRLoss(nn.Module):
    """Minimize negative SI-SNR, excluding audio padding."""

    def __init__(self, pit=False):
        """Enable best-permutation matching for audio-only separation with pit=True."""
        super().__init__()
        self.pit = pit

    def forward(self, pred_sources, source_audios, audio_lengths, **batch):
        """
        Args:
            pred_sources (Tensor): predicted source waveforms of shape (B, S, T).
            source_audios (Tensor): reference waveforms of shape (B, S, T).
            audio_lengths (Tensor): valid waveform lengths before padding, shaped (B,).
        Returns:
            dict: scalar 'loss' tensor, averaged across examples and sources.
        """
        scores = []
        for pred, target, length in zip(pred_sources, source_audios, audio_lengths):
            length = int(length.item())
            pred = pred[..., :length]
            target = target[..., :length]
            pred = align_sources(pred, target, pit=self.pit)
            scores.append(si_snr(pred, target))

        return {"loss": -torch.stack(scores).mean()}
