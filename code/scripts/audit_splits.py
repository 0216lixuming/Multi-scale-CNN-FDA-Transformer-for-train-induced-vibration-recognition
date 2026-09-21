# -*- coding: utf-8 -*-
"""Leakage audit and class-proportion check for every partition."""
import os, sys, glob, json, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.normpath(os.path.join(HERE, '..'))
SP = os.path.join(BASE, 'outputs', 'revision_splits')
OUTD = os.path.join(BASE, 'outputs', 'revision_results', 'dataset')
os.makedirs(OUTD, exist_ok=True)

with open(os.path.join(SP, 'window_bank.pkl'), 'rb') as f:
    bank = pickle.load(f)
lab = np.asarray(bank['labels']); ev = np.asarray(bank['ev_ids']); loc = np.asarray(bank['locations'])
N = len(lab)
audit = {}

def evset(idx):
    return set(x for x in np.unique(ev[np.asarray(idx)]) if x >= 0)

def check(name, fold):
    tr = np.asarray(fold['train']); va = np.asarray(fold.get('val', [])); te = np.asarray(fold['test'])
    e_tr, e_va, e_te = evset(tr), evset(va), evset(te)
    r = dict(name=name,
             n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)),
             ev_train=len(e_tr), ev_val=len(e_va), ev_test=len(e_te),
             pos_train=float(lab[tr].mean()), pos_val=float(lab[va].mean()) if len(va) else None,
             pos_test=float(lab[te].mean()),
             val_frac_of_pool=float(len(va) / max(1, len(tr) + len(va))),
             leak_train_val=len(e_tr & e_va), leak_train_test=len(e_tr & e_te),
             leak_val_test=len(e_va & e_te))
    r['leak_any'] = bool(r['leak_train_val'] or r['leak_train_test'] or r['leak_val_test'])
    return r

print('=' * 108)
print('[A] main split: site-stratified + event-grouped 70/15/15')
print('=' * 108)
with open(os.path.join(SP, 'split_event_grouped.pkl'), 'rb') as f:
    sp = pickle.load(f)
main = check('main_70_15_15', sp)
print(f"{'subset':<8}{'windows':>9}{'share':>8}{'pos ratio':>8}{'events':>8}   event sets pairwise disjoint")
print('-' * 108)
for k, tag in (('train', 'train'), ('val', 'val'), ('test', 'test')):
    n = main[f'n_{tag}']
    print(f"{tag:<8}{n:>9}{n/N*100:>7.1f}%{main['pos_'+tag]:>8.3f}{main['ev_'+tag]:>8}"
          f"   {'OK no overlap' if not main['leak_any'] else 'FAIL overlap'}")
audit['main'] = main
print(f"leakage check: train&val={main['leak_train_val']}  train&test={main['leak_train_test']}  "
      f"val&test={main['leak_val_test']}  -> {'PASS' if not main['leak_any'] else '!!! FAIL'}")

print()
print('=' * 108)
print('[B] within-fold leakage audit for each LOO fold')
print('=' * 108)
for proto in ('loo_location', 'loo_city', 'loo_crosscity'):
    d = os.path.join(SP, proto)
    if not os.path.isdir(d):
        continue
    files = sorted(glob.glob(os.path.join(d, '*.pkl')))
    if not files:
        continue
    print(f'\n--- {proto} ({len(files)} fold) ---')
    print(f"{'fold':<14}{'train win':>10}{'val win':>10}{'test win':>10}{'val share':>9}"
          f"{'train events':>9}{'test events':>9}   leakage")
    print('-' * 108)
    bad = 0
    for fp in files:
        nm = os.path.basename(fp).replace('held_', '').replace('.pkl', '')
        with open(fp, 'rb') as f:
            fold = pickle.load(f)
        r = check(f'{proto}/{nm}', fold)
        audit[f'{proto}/{nm}'] = r
        if r['leak_any']:
            bad += 1
        print(f"{nm:<14}{r['n_train']:>10}{r['n_val']:>10}{r['n_test']:>10}"
              f"{r['val_frac_of_pool']*100:>8.1f}%{r['ev_train']:>9}{r['ev_test']:>9}"
              f"   {'FAIL leakage!' if r['leak_any'] else 'OK'}")
    print('-' * 108)
    print(f"  {proto}: {'all passed OK' if bad == 0 else f'!!! {bad} folds have event leakage'}")

print()
print('=' * 108)
print('[C] val share consistency')
print('=' * 108)
vf = [(k, v['val_frac_of_pool']) for k, v in audit.items() if v['n_val'] > 0]
arr = np.array([x[1] for x in vf])
print(f'  total {len(vf)} splits; val share of (train+val): mean={arr.mean()*100:.1f}% '
      f'range=[{arr.min()*100:.1f}%, {arr.max()*100:.1f}%]')
odd = [(k, v) for k, v in vf if abs(v - 0.15) > 0.03]
if odd:
    print('  splits deviating from 15% by more than +/-3pp:')
    for k, v in sorted(odd, key=lambda z: -z[1]):
        print(f'    {k:<32} {v*100:.1f}%')
    print('  -> report the actual share in the paper, or re-split uniformly; val is only used for early stopping and thresholds, it does not affect the conclusion,')
    print('    folds need not have identical shares (sites differ in event count), per-fold details below')

print()
print('=' * 108)
print('[D] event-level statistical power (easy to overlook but important)')
print('=' * 108)
print(f"  main split test: {main['n_test']:,} windows / {main['ev_test']} events")
print('  event-level metrics (E-F1 / mIoU / FP-per-hour) are determined by only these {} events;'.format(main['ev_test']))
print('  changing the seed changes the model, not the event sampling -> seed std cannot reflect the uncertainty of event-level metrics.')
print('  suggestion: also report the "event bootstrap 95% CI" for event-level metrics (resample the {} events 2000 times).'
      .format(main['ev_test']))
tot_ev = len(evset(np.arange(N)))
print('  for reference, all paper sites have {} events in total, test used only {:.0f}%'
      .format(tot_ev, main['ev_test'] / tot_ev * 100))

with open(os.path.join(OUTD, 'split_audit.json'), 'w', encoding='utf-8') as f:
    json.dump(audit, f, ensure_ascii=False, indent=1)
print(f'\nsaved to: {os.path.join(OUTD, "split_audit.json")}')
