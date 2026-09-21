#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_synthetic_bank.py -- generate a small SYNTHETIC window bank and a matching
event-grouped split, so that the released pipeline can be exercised end to end
without any field data.

The synthetic signals come from a parametric model: a low-level band-limited
background plus train-passage-like bursts whose envelope rises to a peak and
decays, with their energy concentrated in the 30-100 Hz band. They are NOT
samples of, and are not derived from, any field record.

Writes, in the layout the released code expects:

    <repo>/code/outputs/revision_splits/window_bank.pkl
    <repo>/code/outputs/revision_splits/split_event_grouped.pkl

Usage:
    python make_synthetic_bank.py
    python make_synthetic_bank.py --recs-per-loc 2 --seconds 120
"""
import argparse
import os
import pickle
import sys

import numpy as np

SR, WIN, HOP = 512, 1024, 256
ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(ROOT, 'code', 'outputs', 'revision_splits')


def band_limited(n, lo, hi, rng):
    """Zero-mean noise whose energy lies in [lo, hi] Hz at SR."""
    x = rng.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    X[(f < lo) | (f > hi)] = 0.0
    y = np.fft.irfft(X, n=n)
    s = float(y.std())
    return y / s if s > 0 else y


def passage_envelope(n, rng):
    """Onset - peak - decay envelope, normalised to a peak of one."""
    t = np.linspace(0.0, 1.0, n)
    attack = float(rng.uniform(0.10, 0.25))
    rise = 1.0 - np.exp(-t / max(attack, 1e-3))
    decay = np.exp(-t / float(rng.uniform(0.35, 0.60)))
    env = rise * decay
    m = float(env.max())
    return env / m if m > 0 else env


def make_recording(seconds, rng, n_events):
    """One synthetic recording; returns (signal, list of (start, end) samples)."""
    n = int(seconds * SR)
    sig = 0.15 * band_limited(n, 5.0, 200.0, rng)
    events, cursor = [], int(0.10 * n)
    for _ in range(n_events):
        dur = int(float(rng.uniform(6.0, 11.0)) * SR)
        if cursor + dur + int(2.0 * SR) >= n:
            break
        env = passage_envelope(dur, rng)
        body = band_limited(dur, 30.0, 100.0, rng)
        sig[cursor:cursor + dur] += float(rng.uniform(1.0, 3.0)) * env * body
        events.append((cursor, cursor + dur))
        cursor += dur + int(rng.uniform(4.0, 12.0) * SR)
    return sig, events


def windowise(sig, loc, events, ev_id_base, rng, out):
    """Cut windows at HOP; label 1 when >= 50 % of the window is inside an event."""
    n_win = (len(sig) - WIN) // HOP + 1
    z = (sig - sig.mean()) / (sig.std() + 1e-8)          # per-recording z-score
    cov = np.zeros(n_win, dtype=np.float32)
    ev_of = np.full(n_win, -1, dtype=np.int64)
    for k, (s, e) in enumerate(events):
        i0 = max(0, (s - WIN) // HOP)
        i1 = min(n_win, e // HOP + 2)
        for i in range(i0, i1):
            a, b = i * HOP, i * HOP + WIN
            c = (min(b, e) - max(a, s)) / WIN
            if c > cov[i]:
                cov[i] = c
                ev_of[i] = ev_id_base + k
    for i in range(n_win):
        out['windows'].append(z[i * HOP:i * HOP + WIN])
        out['labels'].append(1 if cov[i] >= 0.5 else 0)
        out['ev_ids'].append(int(ev_of[i]))
        out['starts'].append(i * HOP)
        out['locations'].append(loc)
        out['directions'].append(int(rng.integers(1, 3)) if cov[i] >= 0.5 else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--locs', type=int, default=3)
    ap.add_argument('--recs-per-loc', type=int, default=3)
    ap.add_argument('--seconds', type=float, default=180.0)
    ap.add_argument('--events-per-rec', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', type=str, default=DEFAULT_OUT)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    out = {k: [] for k in ('windows', 'labels', 'directions', 'ev_ids',
                           'starts', 'locations')}
    ev_total = 0
    for loc in range(a.locs):
        for _ in range(a.recs_per_loc):
            sig, events = make_recording(a.seconds, rng, a.events_per_rec)
            windowise(sig, loc, events, ev_total, rng, out)
            ev_total += len(events)

    bank = dict(windows=np.asarray(out['windows'], dtype=np.float32),
                labels=np.asarray(out['labels'], dtype=np.int64),
                directions=np.asarray(out['directions'], dtype=np.int8),
                ev_ids=np.asarray(out['ev_ids'], dtype=np.int64),
                starts=np.asarray(out['starts'], dtype=np.int64),
                locations=np.asarray(out['locations'], dtype=np.int64))

    # ---- event-grouped 70/15/15 split over event identifiers ----
    ev_all = sorted({int(e) for e in bank['ev_ids'] if e >= 0})
    perm = np.random.default_rng(a.seed + 1).permutation(len(ev_all))
    n_ev = len(ev_all)
    n_tr, n_va = int(0.70 * n_ev), int(0.15 * n_ev)
    groups = {'train': perm[:n_tr], 'val': perm[n_tr:n_tr + n_va],
              'test': perm[n_tr + n_va:]}

    neg = np.where(bank['ev_ids'] < 0)[0]
    r2 = np.random.default_rng(a.seed + 2)
    r2.shuffle(neg)
    c1, c2 = int(0.70 * len(neg)), int(0.85 * len(neg))
    neg_k = {'train': neg[:c1], 'val': neg[c1:c2], 'test': neg[c2:]}

    split = {}
    for k in ('train', 'val', 'test'):
        evs = [ev_all[i] for i in groups[k]]
        pos = np.where(np.isin(bank['ev_ids'], evs))[0]
        split[k] = np.sort(np.concatenate([pos, neg_k[k]])).astype(np.int64)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'window_bank.pkl'), 'wb') as f:
        pickle.dump(bank, f, protocol=4)
    with open(os.path.join(a.out, 'split_event_grouped.pkl'), 'wb') as f:
        pickle.dump(split, f, protocol=4)

    print('synthetic bank written to %s' % a.out)
    print('  windows %s   positives %d (%.3f)   events %d'
          % (bank['windows'].shape, int(bank['labels'].sum()),
             float(bank['labels'].mean()), n_ev))
    for k in ('train', 'val', 'test'):
        lab = bank['labels'][split[k]]
        nev = len(set(bank['ev_ids'][split[k]].tolist()) - {-1})
        print('  %-5s %6d windows  %5d positives  %3d events' % (k, len(split[k]), int(lab.sum()), nev))
    print('\nNote: SYNTHETIC data. It exercises the pipeline; it does not '
          'reproduce any number reported in the paper.')
    print('Note: this also wrote a synthetic split_event_grouped.pkl over the '
          'released manifest at that path.')
    print('      Run `python setup_layout.py` again to restore the released one.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
