# -*- coding: utf-8 -*-
import os, sys, pickle, time
import numpy as np

SRC = os.environ.get('BANK_SRC', 'data/revision_splits/window_bank.pkl')
DST = os.environ.get('BANK_DST', 'outputs/revision_splits/window_bank.pkl')
CUT_BINS = 2

os.makedirs(os.path.dirname(DST), exist_ok=True)
t0 = time.time()
print('loading source bank ...', flush=True)
with open(SRC, 'rb') as f:
    bank = pickle.load(f)
W = np.ascontiguousarray(bank['windows'])
N, T = W.shape
print(f'windows: {W.shape} | starting chunked high-pass ({CUT_BINS} bins zeroed) ...', flush=True)

out = np.empty_like(W)
BLOCK = 20000
for s in range(0, N, BLOCK):
    e = min(s + BLOCK, N)
    X = np.fft.rfft(W[s:e], axis=1)
    X[:, :CUT_BINS] = 0.0
    out[s:e] = np.fft.irfft(X, n=T, axis=1).astype(np.float32)
    if s % (BLOCK * 5) == 0:
        print(f'  {e}/{N}', flush=True)

bank['windows'] = out
with open(DST, 'wb') as f:
    pickle.dump(bank, f)
print(f'saved to: {DST} ({time.time()-t0:.1f}s)', flush=True)

chk = np.abs(np.fft.rfft(out[:1000], axis=1))
print(f'verify (first 1000 windows): bin0 energy={chk[:,0].mean():.3e} bin1 energy={chk[:,1].mean():.3e} (should be ~=0)')
print(f'verify: total energy retention={np.square(out).sum()/np.square(W).sum():.4f} (should be ~=1, only the very low frequencies are dropped)')
