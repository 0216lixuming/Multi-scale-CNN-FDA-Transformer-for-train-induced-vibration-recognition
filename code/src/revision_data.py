# -*- coding: utf-8 -*-
import os
import pickle
import numpy as np

def load_bank(bank_path):
    with open(bank_path, 'rb') as f:
        return pickle.load(f)

def materialize(bank, idx):
    return dict(
        windows=np.ascontiguousarray(bank['windows'][idx]),
        labels=bank['labels'][idx].copy(),
        directions=bank['directions'][idx].copy(),
        ev_ids=bank['ev_ids'][idx].copy(),
        starts=bank['starts'][idx].copy(),
        locations=bank['locations'][idx].copy(),
    )

def load_split(bank_path, split_path):
    bank = load_bank(bank_path)
    with open(split_path, 'rb') as f:
        sp = pickle.load(f)
    out = {}
    for k in ('train', 'val', 'test'):
        out[k] = materialize(bank, sp[k]) if k in sp else None
    return out, bank
