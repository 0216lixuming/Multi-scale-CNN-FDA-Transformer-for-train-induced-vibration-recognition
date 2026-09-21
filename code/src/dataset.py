# -*- coding: utf-8 -*-
import numpy as np
import torch
import threading
import queue
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from typing import Dict, List, Tuple, Optional
from scipy.fft import fft, ifft
from scipy import signal as scipy_signal


class _ThreadPrefetchLoader:

    def __init__(self, loader: DataLoader, maxsize: int = 3):
        self.loader = loader
        self.maxsize = maxsize

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        q = queue.Queue(maxsize=self.maxsize)
        it = iter(self.loader)
        state = {'error': None}
        rng_state = torch.random.get_rng_state()

        def _feed():
            torch.set_rng_state(rng_state)
            try:
                for item in it:
                    q.put(item)
                q.put(None)
            except Exception as e:
                state['error'] = e
                q.put(None)

        t = threading.Thread(target=_feed, daemon=True)
        t.start()
        while True:
            item = q.get()
            if item is None:
                if state['error'] is not None:
                    raise state['error']
                break
            yield item


class SignalAugmentor:

    def __init__(self, config: dict):
        aug_cfg = config['dataset']['augmentation']
        self.enabled = aug_cfg['enabled']
        self.snr_range = aug_cfg['gaussian_noise_snr']
        self.shift_max = aug_cfg['time_shift_max']
        self.amp_range = aug_cfg['amplitude_scale']
        self.stretch_range = aug_cfg['time_stretch']
        self.freq_mask_width = aug_cfg['freq_mask_max_width']
        self.mixup_alpha = aug_cfg['mixup_alpha']

    def __call__(self, window: np.ndarray, p: float = 0.5) -> np.ndarray:
        if not self.enabled:
            return window

        x = window.copy()
        if np.random.rand() < p:
            x = self.add_gaussian_noise(x)
        if np.random.rand() < p:
            x = self.time_shift(x)
        if np.random.rand() < p:
            x = self.amplitude_scale(x)
        if np.random.rand() < p * 0.5:
            x = self.frequency_mask(x)
        return x

    def add_gaussian_noise(self, x: np.ndarray) -> np.ndarray:
        snr_db = np.random.uniform(*self.snr_range)
        sig_power = np.mean(x ** 2) + 1e-10
        noise_power = sig_power / (10 ** (snr_db / 10))
        noise = np.random.normal(0, np.sqrt(noise_power), len(x))
        return (x + noise).astype(np.float32)

    def time_shift(self, x: np.ndarray) -> np.ndarray:
        shift = np.random.randint(-self.shift_max, self.shift_max + 1)
        return np.roll(x, shift).astype(np.float32)

    def amplitude_scale(self, x: np.ndarray) -> np.ndarray:
        scale = np.random.uniform(*self.amp_range)
        return (x * scale).astype(np.float32)

    def frequency_mask(self, x: np.ndarray) -> np.ndarray:
        X = fft(x)
        n = len(X) // 2
        mask_width = np.random.randint(1, self.freq_mask_width + 1)
        start = np.random.randint(0, max(1, n - mask_width))
        X[start:start + mask_width] = 0
        X[-start - mask_width:-start] = 0
        return np.real(ifft(X)).astype(np.float32)

    @staticmethod
    def mixup(x1: np.ndarray, x2: np.ndarray, alpha: float = 0.2
              ) -> Tuple[np.ndarray, float]:
        lam = np.random.beta(alpha, alpha)
        mixed = (lam * x1 + (1 - lam) * x2).astype(np.float32)
        return mixed, lam


class VibrationDataset(Dataset):

    def __init__(self, windows: np.ndarray, labels: np.ndarray,
                 directions: np.ndarray = None,
                 config: dict = None,
                 augmentor: SignalAugmentor = None,
                 is_training: bool = False):
        self.windows = windows
        self.labels = labels.astype(np.int64)
        self.directions = directions if directions is not None else np.zeros(len(labels), dtype=np.int64)
        self.config = config
        self.augmentor = augmentor
        self.is_training = is_training
        self.sr = config['data']['sampling_rate'] if config else 1024

        if config:
            stft_cfg = config['features']['stft']
            self.stft_nperseg = stft_cfg['win_length']
            self.stft_noverlap = stft_cfg['win_length'] - stft_cfg['hop_length']
            self.stft_nfft = stft_cfg['n_fft']
        else:
            self.stft_nperseg = 256
            self.stft_noverlap = 224
            self.stft_nfft = 256

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        window = self.windows[idx].copy()
        label = self.labels[idx]
        direction = self.directions[idx]

        if self.is_training and self.augmentor is not None:
            window = self.augmentor(window, p=0.5)

        time_view = torch.from_numpy(window).unsqueeze(0).float()

        return {
            'time': time_view,
            'label': torch.tensor(label, dtype=torch.long),
            'direction': torch.tensor(direction, dtype=torch.long),
        }


class SelfSupervisedDataset(Dataset):

    def __init__(self, signals: list, config: dict,
                 window_size: int = 2048, hop_size: int = 512,
                 mask_ratio: float = 0.4):
        self.window_size = window_size
        self.mask_ratio = mask_ratio
        self.sr = config['data']['sampling_rate']

        self.windows = []
        for sig in signals:
            n_win = (len(sig) - window_size) // hop_size + 1
            for i in range(n_win):
                start = i * hop_size
                self.windows.append(sig[start:start + window_size])

        print(f"[INFO] self-supervised dataset: {len(self.windows)} windows "
              f"(mask_ratio={mask_ratio})")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        window = self.windows[idx].copy()
        original = torch.from_numpy(window).float()

        mask_len = int(len(window) * self.mask_ratio)
        mask = np.ones(len(window), dtype=np.float32)

        n_blocks = np.random.randint(2, 6)
        block_size = mask_len // n_blocks
        for _ in range(n_blocks):
            start = np.random.randint(0, max(1, len(window) - block_size))
            mask[start:start + block_size] = 0

        masked_window = window * mask
        masked_input = torch.from_numpy(masked_window).float()
        mask_tensor = torch.from_numpy(mask).float()

        return {
            'masked_input': masked_input.unsqueeze(0),
            'original': original.unsqueeze(0),
            'mask': mask_tensor,
        }


def build_dataloaders(train_data: dict, val_data: dict, test_data: dict,
                      config: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    ds_cfg = config['dataset']
    aug_cfg = ds_cfg['augmentation']

    augmentor = SignalAugmentor(config) if aug_cfg['enabled'] else None

    train_ds = VibrationDataset(
        train_data['windows'], train_data['labels'], train_data['directions'],
        config=config, augmentor=augmentor, is_training=True
    )
    val_ds = VibrationDataset(
        val_data['windows'], val_data['labels'], val_data['directions'],
        config=config, augmentor=None, is_training=False
    )
    test_ds = VibrationDataset(
        test_data['windows'], test_data['labels'], test_data['directions'],
        config=config, augmentor=None, is_training=False
    )

    train_labels = train_data['labels']
    class_counts = np.bincount(train_labels, minlength=2)
    class_weights = 1.0 / (class_counts + 1)
    sample_weights = class_weights[train_labels]
    oversample_factor = aug_cfg.get('oversample_positive', 5)  # extra weight on positive windows
    sample_weights[train_labels == 1] *= oversample_factor

    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(train_labels),
        replacement=True
    )

    bs = config['training']['batch_size']
    nw = ds_cfg.get('num_workers', 0)
    pin = ds_cfg.get('pin_memory', True)

    train_loader = DataLoader(
        train_ds, batch_size=bs, sampler=sampler,
        num_workers=nw, pin_memory=pin, drop_last=True
    )
    if nw == 0 and ds_cfg.get('prefetch_thread', True):
        train_loader = _ThreadPrefetchLoader(train_loader)
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=pin
    )

    print(f"[INFO] DataLoader built: "
          f"Train {len(train_loader)} batches, "
          f"Val {len(val_loader)} batches, "
          f"Test {len(test_loader)} batches")

    return train_loader, val_loader, test_loader

