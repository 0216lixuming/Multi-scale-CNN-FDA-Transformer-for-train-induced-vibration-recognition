# -*- coding: utf-8 -*-
"""Train and evaluate the proposed model on the event-grouped split; one metrics JSON and one prediction .npz per model and seed."""
import os, sys, json, copy, pickle, time, argparse, random
import pandas as pd
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

from data_loader import load_config
from dataset import build_dataloaders, SelfSupervisedDataset
from models.mscnn_transformer import MSFreqAttnTransformer, MaskedSignalModelingHead
from losses import CompositeLoss
from trainer import Trainer, SelfSupervisedTrainer
from evaluator import Evaluator
from sklearn.metrics import f1_score, roc_auc_score

BASE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SPLIT = os.path.join(BASE, 'outputs', 'revision_splits', 'split_event_grouped.pkl')
CKPT = os.path.join(BASE, 'outputs', 'revision_checkpoints')
RES = os.path.join(BASE, 'outputs', 'revision_results', 'event_grouped')
os.makedirs(CKPT, exist_ok=True)
os.makedirs(RES, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument('--seeds', type=str, default='42 2024 2025 2026 2027')
parser.add_argument('--models', type=str,
                    default='proposed')
parser.add_argument('--pretrain-epochs', type=int, default=30)
args = parser.parse_args()
SEEDS = [int(s) for s in args.seeds.split()]
MODELS = args.models.split()

config = load_config(os.path.join(BASE, 'config', 'config_gpu.yaml'))
if sys.platform == 'win32':
    config['dataset']['num_workers'] = 0
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[device] {device}", flush=True)
if torch.cuda.is_available():
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True

def build_model(name, cfg):
    if name == 'proposed':
        return MSFreqAttnTransformer(cfg)
    raise ValueError(name)

from revision_data import load_split
SPLIT_BANK = os.path.join(BASE, 'outputs', 'revision_splits', 'window_bank.pkl')
sd, bank = load_split(SPLIT_BANK, SPLIT)
train_data, val_data, test_data = sd['train'], sd['val'], sd['test']
print(f"[data] train {len(train_data['labels'])} / val {len(val_data['labels'])} / test {len(test_data['labels'])} "
      f"(pos ratio {test_data['labels'].mean():.3f})", flush=True)

evaluator = Evaluator(config)
all_res = {}

pretrain_path = os.path.join(CKPT, 'pretrained_encoder.pt')
if not os.path.exists(pretrain_path):
    print("[note] pretrained_encoder.pt does not exist, proposed will be randomly initialized; run scripts/run_pretrain.py first", flush=True)

for s in SEEDS:
    for name in MODELS:
        all_res.setdefault(name, {})
        out_path = os.path.join(RES, f'{name}_seed{s}.json')
        if os.path.exists(out_path):
            with open(out_path) as f:
                all_res[name][s] = json.load(f)
            print(f"[skip] {name} seed{s} (exists)", flush=True)
            continue
        set_seed(s)
        train_loader, val_loader, test_loader = build_dataloaders(train_data, val_data, test_data, config)
        model = build_model(name, config)
        if name == 'proposed' and os.path.exists(pretrain_path):
            state = torch.load(pretrain_path, map_location='cpu', weights_only=True)
            model_dict = model.state_dict()
            _DERIVED_BUF = ('prior_log_anchor', 'sinusoidal_pe')  # computed in __init__, not learned: never restore from a checkpoint
            filtered = {k: w for k, w in state.items()
                        if k in model_dict and tuple(model_dict[k].shape) == tuple(w.shape)
                        and not any(k.endswith(_s) for _s in _DERIVED_BUF)}
            _n_skip = len(state) - len(filtered)
            model.load_state_dict(filtered, strict=False)
        cfg = copy.deepcopy(config)
        if name in ('lstm', 'gru', 'cnnlstm'):
            cfg['training']['optimizer']['lr'] = 1e-4
        if name == 'proposed':
            crit = CompositeLoss(cfg)
        else:
            crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([18.0]))
        ckpt_dir = os.path.join(CKPT, f'{name}_seed{s}')
        os.makedirs(ckpt_dir, exist_ok=True)
        t0 = time.time()
        Trainer(model, crit, cfg, device).fit(train_loader, val_loader, save_dir=ckpt_dir)
        train_time = time.time() - t0
        vp, _, vl = evaluator.predict(model, val_loader, device)
        best_thr, best_f1 = 0.5, 0.0
        for th in np.arange(0.5, 1.0, 0.02):
            f1 = f1_score(vl, (vp >= th).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_thr = f1, th
        tp, _, tl = evaluator.predict(model, test_loader, device)
        preds = (tp >= best_thr).astype(int)
        m = evaluator.window_level_metrics(preds, tl, tp)
        m['auprc_thr'] = None
        res = dict(seed=s, threshold=float(best_thr), val_f1=float(best_f1),
                   window_metrics=m, training_time_sec=float(train_time),
                   parameters=int(sum(p.numel() for p in model.parameters())))
        np.savez_compressed(out_path.replace('.json', '.npz'), probs=tp, preds=preds, labels=tl)
        with open(out_path, 'w') as f:
            json.dump(res, f, indent=2)
        all_res[name][s] = res
        print(f"[done] {name} seed{s}: F1={m['f1']:.4f} AUROC={m['auroc']:.4f} thr={best_thr} "
              f"({train_time/3600:.2f}h)", flush=True)

summary = {}
for name in MODELS:
    seeds = sorted(all_res[name].keys())
    mets = ['precision', 'recall', 'f1', 'accuracy', 'auroc', 'auprc']
    entry = {'seeds': seeds, 'threshold': [all_res[name][s]['threshold'] for s in seeds]}
    for mt in mets:
        vals = [all_res[name][s]['window_metrics'].get(mt) for s in seeds]
        vals = [v for v in vals if v is not None]
        if vals:
            entry[mt] = dict(mean=float(np.mean(vals)), std=float(np.std(vals)))
    entry['parameters'] = all_res[name][seeds[0]].get('parameters')
    summary[name] = entry

def mcnemar_p(b, c):
    from scipy.stats import binom
    n = b + c
    if n == 0:
        return 1.0
    p = 2.0 * binom.cdf(min(b, c), n, 0.5)
    return float(min(p, 1.0))

prop = 'proposed'
for name in MODELS:
    if name == prop:
        continue
    b = c = 0
    auc_diffs = []
    for s in sorted(all_res[name].keys()):
        d1 = np.load(os.path.join(RES, f'{prop}_seed{s}.npz'))
        d2 = np.load(os.path.join(RES, f'{name}_seed{s}.npz'))
        p1, p2, lab = d1['preds'], d2['preds'], d1['labels']
        b += int(((p1 == 1) & (p2 == 0)).sum())
        c += int(((p1 == 0) & (p2 == 1)).sum())
        pr1, pr2 = d1['probs'], d2['probs']
        auc_diffs.append(roc_auc_score(lab, pr1) - roc_auc_score(lab, pr2))
    rng = np.random.default_rng(42)
    n_test = len(lab)
    idx = np.arange(n_test)
    counts = 0
    N_B = 2000
    diffs_boot = []
    for _ in range(N_B):
        ii = rng.choice(idx, n_test, replace=True)
        d = roc_auc_score(lab[ii], pr1[ii]) - roc_auc_score(lab[ii], pr2[ii])
        diffs_boot.append(d)
    p_auc = float(np.mean(np.array(diffs_boot) <= 0))
    summary[name]['mcnemar'] = dict(discordant_proposed_fp=b, discordant_other_fp=c,
                                    p=float(mcnemar_p(b, c)))
    summary[name]['auc_bootstrap'] = dict(mean_diff=float(np.mean(auc_diffs)),
                                          p=float(p_auc))

with open(os.path.join(RES, 'summary_stats.json'), 'w') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
print("[ALL DONE]", flush=True)

