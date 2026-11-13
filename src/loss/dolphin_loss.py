import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchmetrics.functional.audio import signal_noise_ratio


class DolphinLoss(nn.Module):
    """
    Minimize sum of negative SNR and negative magnitude-STFT SNR.
    """

    def __init__(self, n_fft=512, hop_length=128, base_alpha=0.4):
        """
        Args:
            n_fft (int): size of Fourier transform.
            hop_length (int): the distance between neighboring sliding window frames.
            base_alpha (float): default weight for the frequency part of loss.
        """
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.base_alpha = base_alpha

        scale = 0.5 * self.n_fft / math.sqrt(self.hop_length)
        window = torch.hann_window(self.n_fft) * (math.sqrt(2 / 3) / scale)
        self.register_buffer("window", window, persistent=False)

    def _get_alpha(self, epoch: int):
        """
        Calculate weight for the frequency part of loss.
        Args:
            epoch (int): current epoch.
        Returns:
            alpha (float): weight for the frequency part of loss.
        """
        exponent = 0 if epoch < 80 else 1 + (epoch - 80) // 5
        return self.base_alpha * 0.8**exponent

    def _magnitude_calculation(self, audios: Tensor):
        """
        Args:
            audios (Tensor): audios of shape (S, T).
        Returns:
            magnitudes (Tensor): STFT magnitudes of shape (S, F, T_spec).
        """
        length = audios.shape[-1]
        padded_length = max(
            self.n_fft, math.ceil(length / self.hop_length) * self.hop_length
        )
        audios = F.pad(audios, (0, padded_length - length))

        stft = torch.stft(
            audios,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window.to(device=audios.device, dtype=torch.float32),
            center=False,
            return_complex=True,
        )
        return torch.sqrt(stft.real**2 + stft.imag**2 + 1e-10)

    def forward(
        self,
        pred_sources: Tensor,
        source_audios: Tensor,
        audio_lengths: Tensor,
        epoch: int,
        **batch
    ):
        """
        Args:
            pred_sources (Tensor): predicted source waveforms of shape (B, S, T).
            source_audios (Tensor): reference waveforms of shape (B, S, T).
            audio_lengths (Tensor): valid waveform lengths before padding, shaped (B,).
            epoch (int): current epoch.
        Returns:
            dict: scalar 'loss' tensor, averaged across examples and sources.
        """
        losses = []
        alpha = self._get_alpha(epoch)
        with torch.autocast(device_type=pred_sources.device.type, enabled=False):
            for pred, target, length in zip(pred_sources, source_audios, audio_lengths):
                length = int(length.item())
                pred = pred[..., :length].float()
                target = target[..., :length].float()
                pred = pred - pred.mean(dim=-1, keepdim=True)
                target = target - target.mean(dim=-1, keepdim=True)

                time_loss = -signal_noise_ratio(pred, target, zero_mean=False)
                time_loss = time_loss.clamp_min(-30)

                pred_magnitude = self._magnitude_calculation(pred).flatten(start_dim=1)
                target_magnitude = self._magnitude_calculation(target).flatten(
                    start_dim=1
                )
                freq_loss = -signal_noise_ratio(pred_magnitude, target_magnitude)

                losses.append((1 - alpha) * time_loss + alpha * freq_loss)

        return {"loss": torch.stack(losses).mean()}
