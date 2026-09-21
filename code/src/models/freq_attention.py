# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import numpy as np
import math


class FrequencyDomainAttention(nn.Module):
    def __init__(self, channels: int, seq_len: int, sr: int = 512,
                 pool_factor: int = 1, low_hz: float = 30.0,
                 high_hz: float = 100.0, reduction: int = 4,
                 prior_weight: float = 2.0, low_floor_hz: float = 0.0):
        super().__init__()
        self.channels = channels
        self.seq_len = seq_len

        effective_sr = sr / pool_factor
        freq_resolution = effective_sr / seq_len
        assert seq_len % 2 == 0, f"seq_len must be even (got {seq_len}) so that rfft length is seq_len//2+1"
        n_freq_bins = seq_len // 2 + 1  # 513 = full rfft length, Nyquist bin included
        self._floor_bin = int(round(low_floor_hz / freq_resolution)) if low_floor_hz > 0 else 0

        log_prior = torch.zeros(n_freq_bins)
        low_bin = int(round(low_hz / freq_resolution))
        high_bin = min(int(round(high_hz / freq_resolution)) + 1, n_freq_bins)  # +1 makes the band inclusive of 100 Hz
        log_prior[low_bin:high_bin] = math.log(prior_weight)
        self.register_buffer('prior_log_anchor', log_prior)
        self._low_bin, self._high_bin = low_bin, high_bin
        self._n_freq_bins = n_freq_bins

        self.delta = nn.Parameter(torch.zeros(n_freq_bins))

        mid_channels = max(channels // reduction, 4)
        self.se_block = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, mid_channels),
            nn.GELU(),
            nn.Linear(mid_channels, channels),
            nn.Sigmoid(),
        )

        bottleneck_dim = min(n_freq_bins, 128)
        self.freq_transform = nn.Sequential(
            nn.Linear(n_freq_bins, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, n_freq_bins),
        )
        nn.init.zeros_(self.freq_transform[2].weight)
        nn.init.zeros_(self.freq_transform[2].bias)

        self.lambda_ = nn.Parameter(torch.tensor(0.1))

        self.mix_logit = nn.Parameter(torch.tensor(-0.4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        x_fft = torch.fft.rfft(x, dim=-1)
        magnitude = torch.abs(x_fft[:, :, :self._n_freq_bins])
        phase = torch.angle(x_fft[:, :, :self._n_freq_bins])

        delta = self.delta.clamp(-3.0, 3.0)  # bound the perturbation so the gain stays positive
        if self._floor_bin > 0:
            delta = delta.clone()
            delta[:self._floor_bin] = 0.0
        gain = torch.exp(self.prior_log_anchor + delta)
        gain = gain / (gain.mean() + 1e-6)

        channel_attn = self.se_block(magnitude)
        channel_attn = channel_attn.unsqueeze(-1)

        mix = torch.sigmoid(self.mix_logit)
        attn = (1.0 - mix) + mix * channel_attn * gain
        attn = attn / (attn.mean(dim=-1, keepdim=True) + 1e-6)

        enhanced_magnitude = magnitude * attn + self.lambda_ * self.freq_transform(magnitude)
        enhanced_fft = enhanced_magnitude * torch.exp(1j * phase)
        return torch.fft.irfft(enhanced_fft, n=T, dim=-1)

    def get_attention_weights(self) -> dict:
        with torch.no_grad():
            delta = self.delta.clamp(-3.0, 3.0)
            if self._floor_bin > 0:
                delta = delta.clone()
                delta[:self._floor_bin] = 0.0
            gain = torch.exp(self.prior_log_anchor + delta).cpu().numpy()
            gain = gain / (gain.mean() + 1e-6)
            mix = float(torch.sigmoid(self.mix_logit).item())
            lam = float(self.lambda_.item())
        lo, hi = self._low_bin, self._high_bin
        in_c, out_c = gain[lo:hi].mean(), np.concatenate([gain[:lo], gain[hi:]]).mean()
        return {
            'prior_gain': gain.tolist(),
            'contrast_ratio': float(in_c / out_c),
            'mix': mix,
            'lambda': lam,
            'target_freq_range': (lo, hi),
            'n_freq_bins': self._n_freq_bins,
        }
