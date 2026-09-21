#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
smoke_test.py -- run the released pipeline end to end on SYNTHETIC data.

It exercises the real components, not a re-implementation: the released config,
the released data loaders, the proposed model, the composite loss, the trainer
and the evaluator. It trains for a couple of epochs on a small synthetic bank,
evaluates on its test split, and asserts that the metrics come out finite and
in range.

It does NOT reproduce any number reported in the paper: the paper's numbers
come from field data, which is not redistributed.

Usage:
    python make_synthetic_bank.py     # first, generate the synthetic bank
    python smoke_test.py
"""
import argparse
import copy
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, 'code')
sys.path.insert(0, os.path.join(CODE, 'src'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--no-pretrain', action='store_true', default=True)
    a = ap.parse_args()

    import torch
    from data_loader import load_config
    from dataset import build_dataloaders
    from revision_data import load_split
    from models.mscnn_transformer import MSFreqAttnTransformer
    from losses import CompositeLoss
    from trainer import Trainer
    from evaluator import Evaluator

    bank_p = os.path.join(CODE, 'outputs', 'revision_splits', 'window_bank.pkl')
    split_p = os.path.join(CODE, 'outputs', 'revision_splits', 'split_event_grouped.pkl')
    if not (os.path.isfile(bank_p) and os.path.isfile(split_p)):
        print('[FAIL] synthetic bank not found. Run:  python make_synthetic_bank.py')
        return 1

    config = load_config(os.path.join(CODE, 'config', 'config_gpu.yaml'))
    if sys.platform == 'win32':
        config['dataset']['num_workers'] = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        config['dataset']['pin_memory'] = False
    print('[device] %s' % device)

    # ---- 1. data -----------------------------------------------------------
    sd, bank = load_split(bank_p, split_p)
    tr, va, te = sd['train'], sd['val'], sd['test']
    print('[data] train %d / val %d / test %d  (pos ratio %.3f)'
          % (len(tr['labels']), len(va['labels']), len(te['labels']),
             float(te['labels'].mean())))
    assert len(tr['labels']) > 0 and len(te['labels']) > 0, 'empty split'
    for k in ('windows', 'labels', 'directions', 'ev_ids', 'starts', 'locations'):
        assert k in bank, 'bank is missing key %r' % k
    assert bank['windows'].shape[1] == 1024, 'windows must be 1024 samples'

    train_loader, val_loader, test_loader = build_dataloaders(tr, va, te, config)
    print('[ok] dataloaders built')

    # ---- 2. model / loss / trainer ----------------------------------------
    torch.manual_seed(42)
    model = MSFreqAttnTransformer(config).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print('[model] %d parameters' % n_par)
    assert n_par == 390873, 'unexpected parameter count %d' % n_par

    cfg = copy.deepcopy(config)
    cfg['training']['epochs'] = int(a.epochs)
    cfg['training']['early_stopping']['patience'] = int(a.epochs)
    crit = CompositeLoss(cfg)

    tmp = tempfile.mkdtemp(prefix='smoke_ckpt_')
    try:
        Trainer(model, crit, cfg, device).fit(train_loader, val_loader, save_dir=tmp)
        print('[ok] training loop completed')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ---- 3. evaluation ----------------------------------------------------
    ev = Evaluator(config)
    probs, preds, labels = ev.predict(model, test_loader, device)
    m = ev.window_level_metrics(preds, labels, probs)
    print('[metrics] F1=%.4f  P=%.4f  R=%.4f  Acc=%.4f  AUROC=%.4f'
          % (m['f1'], m['precision'], m['recall'], m['accuracy'],
             m.get('auroc') if m.get('auroc') is not None else float('nan')))
    for k in ('f1', 'precision', 'recall', 'accuracy'):
        assert np.isfinite(m[k]) and 0.0 <= m[k] <= 1.0, 'metric %s out of range' % k
    assert len(preds) == len(labels) == len(te['labels']), 'prediction length mismatch'
    assert np.isin(preds, [0, 1]).all(), 'predictions must be binary'
    assert 0.0 <= float(np.asarray(probs).min()) and float(np.asarray(probs).max()) <= 1.0, \
        'probabilities must lie in [0, 1]'

    print()
    print('=' * 62)
    print('PASS -- the released pipeline runs end to end on synthetic data.')
    print('This does not reproduce the reported results: those require the')
    print('field records, which are not redistributed.')
    print('=' * 62)
    return 0


if __name__ == '__main__':
    sys.exit(main())
