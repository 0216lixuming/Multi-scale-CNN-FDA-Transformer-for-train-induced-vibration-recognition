# -*- coding: utf-8 -*-
"""Masked-signal-modelling pretraining of the encoder; writes pretrained_encoder.pt."""
import os, sys, json, pickle, random
import pandas as pd
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from data_loader import load_config
from revision_data import load_split
from models.mscnn_transformer import MSFreqAttnTransformer, MaskedSignalModelingHead
from trainer import SelfSupervisedTrainer

BASE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CKPT = os.path.join(BASE, 'outputs', 'revision_checkpoints')
BANK = os.path.join(BASE, 'outputs', 'revision_splits', 'window_bank.pkl')
SPLIT = os.path.join(BASE, 'outputs', 'revision_splits', 'split_event_grouped.pkl')
os.makedirs(CKPT, exist_ok=True)

config = load_config(os.path.join(BASE, 'config', 'config_gpu.yaml'))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[device] {device}", flush=True)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

out_path = os.path.join(CKPT, 'pretrained_encoder.pt')
if os.path.exists(out_path):
    print(f"[skip] {out_path} already exists, skipping pretraining", flush=True)
    sys.exit(0)

set_seed(42)
sd, bank = load_split(BANK, SPLIT)
train_windows = np.ascontiguousarray(sd['train']['windows'])
print(f"training windows: {train_windows.shape} | mask_ratio={config['pretraining']['mask_ratio']} | "
      f"epochs={config['pretraining']['epochs']} batch={config['pretraining']['batch_size']}", flush=True)

class _MaskedWindowDataset(torch.utils.data.Dataset):
    def __init__(self, windows, mask_ratio):
        self.windows = windows
        self.mask_ratio = mask_ratio

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        window = self.windows[idx].copy()
        mask = np.ones(len(window), dtype=np.float32)
        mask_len = int(len(window) * self.mask_ratio)
        n_blocks = np.random.randint(2, 6)
        block = mask_len // n_blocks
        for _ in range(n_blocks):
            start = np.random.randint(0, max(1, len(window) - block))
            mask[start:start + block] = 0
        masked = window * mask
        return {'masked_input': torch.from_numpy(masked).unsqueeze(0),
                'original': torch.from_numpy(window).unsqueeze(0),
                'mask': torch.from_numpy(mask)}

ssl_loader = torch.utils.data.DataLoader(
    _MaskedWindowDataset(train_windows, config['pretraining']['mask_ratio']),
    batch_size=config['pretraining']['batch_size'], shuffle=True,
    num_workers=config['dataset']['num_workers'])
enc = MSFreqAttnTransformer(config)
SelfSupervisedTrainer(enc, MaskedSignalModelingHead(config), config, device).pretrain(ssl_loader, save_dir=CKPT)
print("[pretrain] done ->", out_path, flush=True)
