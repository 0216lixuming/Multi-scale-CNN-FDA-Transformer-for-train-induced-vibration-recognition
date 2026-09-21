# -*- coding: utf-8 -*-
import os
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.swa_utils import AveragedModel, SWALR
from typing import Dict, Optional, Tuple
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score


class Trainer:

    def __init__(self, model: nn.Module, criterion, config: dict,
                 device: torch.device = None):
        self.model = model
        self.criterion = criterion
        self.config = config
        self.train_cfg = config['training']

        if device is None:
            self.device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        self.model.to(self.device)
        if hasattr(criterion, 'to'):
            criterion.to(self.device)

        opt_cfg = self.train_cfg['optimizer']
        fused = self.device.type == 'cuda'
        try:
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=opt_cfg['lr'],
                weight_decay=opt_cfg['weight_decay'],
                fused=fused,
            )
        except TypeError:
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=opt_cfg['lr'],
                weight_decay=opt_cfg['weight_decay'],
            )

        sch_cfg = self.train_cfg['scheduler']
        self.warmup_epochs = sch_cfg.get('warmup_epochs', 5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=sch_cfg.get('T_0', 10),
            T_mult=sch_cfg.get('T_mult', 2),
        )

        swa_cfg = self.train_cfg.get('swa', {})
        self.use_swa = swa_cfg.get('enabled', False)
        self.swa_start = swa_cfg.get('start_epoch', 90)
        self.swa_model = None
        self.swa_scheduler = None

        es_cfg = self.train_cfg['early_stopping']
        self.patience = es_cfg['patience']
        self.monitor = es_cfg.get('monitor', 'val_f1')
        self.best_score = -float('inf')
        self.best_model_state = None
        self.patience_counter = 0

        self.grad_clip = self.train_cfg.get('gradient_clip', 1.0)

        self.history = {'train_loss': [], 'val_loss': [],
                        'train_f1': [], 'val_f1': [],
                        'lr': []}

    def _warmup_lr(self, epoch: int):
        if epoch < self.warmup_epochs:
            warmup_factor = (epoch + 1) / self.warmup_epochs
            for pg in self.optimizer.param_groups:
                pg['lr'] = self.train_cfg['optimizer']['lr'] * warmup_factor

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0
        all_preds, all_labels = [], []
        loss_components = {}

        for batch in train_loader:
            time_input = batch['time'].to(self.device)
            labels = batch['label'].to(self.device)
            directions = batch.get('direction', None)
            if directions is not None:
                directions = directions.to(self.device)

            output = self.model(time_input)

            if hasattr(self.criterion, 'forward') and callable(getattr(self.criterion, 'forward', None)):
                try:
                    loss, losses = self.criterion(output, labels, directions)
                except TypeError:
                    loss = self.criterion(output['logits'].squeeze(-1), labels.float())
                    losses = {'total': loss.item()}
            else:
                loss = self.criterion(output['logits'].squeeze(-1), labels.float())
                losses = {'total': loss.item()}

            self.optimizer.zero_grad()
            loss.backward()
            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            total_loss += loss.item()

            with torch.no_grad():
                preds = (torch.sigmoid(output['logits'].squeeze(-1)) > 0.5).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

            for k, v in losses.items():
                loss_components[k] = loss_components.get(k, 0) + v

        n_batches = len(train_loader)
        avg_loss = total_loss / n_batches
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        acc = accuracy_score(all_labels, all_preds)

        metrics = {
            'loss': avg_loss, 'f1': f1, 'accuracy': acc,
        }
        for k, v in loss_components.items():
            metrics[f'loss_{k}'] = v / n_batches

        return metrics

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0
        all_preds, all_labels, all_probs = [], [], []

        for batch in val_loader:
            time_input = batch['time'].to(self.device)
            labels = batch['label'].to(self.device)
            directions = batch.get('direction', None)
            if directions is not None:
                directions = directions.to(self.device)

            output = self.model(time_input)

            try:
                loss, _ = self.criterion(output, labels, directions)
            except TypeError:
                loss = self.criterion(output['logits'].squeeze(-1), labels.float())

            total_loss += loss.item()
            probs = torch.sigmoid(output['logits'].squeeze(-1)).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            all_preds.extend(preds)
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(val_loader)
        return {
            'loss': avg_loss,
            'f1': f1_score(all_labels, all_preds, zero_division=0),
            'precision': precision_score(all_labels, all_preds, zero_division=0),
            'recall': recall_score(all_labels, all_preds, zero_division=0),
            'accuracy': accuracy_score(all_labels, all_preds),
        }

    def fit(self, train_loader: DataLoader, val_loader: DataLoader,
            save_dir: str = None) -> dict:
        epochs = self.train_cfg['epochs']
        print(f"\n{'=' * 60}")
        print(f"  start training | device: {self.device} | Epochs: {epochs}")
        print(f"  model params: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        print(f"{'=' * 60}")

        if save_dir is None:
            save_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'checkpoints')
        os.makedirs(save_dir, exist_ok=True)

        if self.use_swa:
            self.swa_model = AveragedModel(self.model)
            self.swa_scheduler = SWALR(self.optimizer, swa_lr=1e-4)

        for epoch in range(epochs):
            t_start = time.time()

            self._warmup_lr(epoch)

            train_metrics = self.train_epoch(train_loader)

            val_metrics = self.validate(val_loader)

            if epoch >= self.warmup_epochs:
                if self.use_swa and epoch >= self.swa_start:
                    self.swa_model.update_parameters(self.model)
                    self.swa_scheduler.step()
                else:
                    self.scheduler.step()

            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_f1'].append(train_metrics['f1'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['lr'].append(self.optimizer.param_groups[0]['lr'])

            elapsed = time.time() - t_start

            print(f"  Epoch {epoch + 1:3d}/{epochs} | "
                  f"Train Loss: {train_metrics['loss']:.4f} F1: {train_metrics['f1']:.4f} | "
                  f"Val Loss: {val_metrics['loss']:.4f} F1: {val_metrics['f1']:.4f} "
                  f"P: {val_metrics['precision']:.4f} R: {val_metrics['recall']:.4f} | "
                  f"LR: {self.optimizer.param_groups[0]['lr']:.6f} | "
                  f"{elapsed:.1f}s", flush=True)

            current_score = val_metrics['f1']
            if current_score > self.best_score:
                self.best_score = current_score
                self.best_model_state = copy.deepcopy(self.model.state_dict())  # restore the best epoch at the end
                self.patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.best_model_state,
                    'best_score': self.best_score,
                    'config': self.config,
                }, os.path.join(save_dir, 'best_model.pt'))
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"\n  [early stop] {self.patience} epochs without improvement, stopping")
                    break

        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print(f"\n  restored best model (Val F1: {self.best_score:.4f})")

        if self.use_swa and self.swa_model is not None and epochs > self.swa_start:
            print("  updating BN statistics of the SWA model...", flush=True)
            self.swa_model.train()
            momenta = {}
            for module in self.swa_model.modules():
                if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    module.running_mean = torch.zeros_like(module.running_mean)
                    module.running_var = torch.ones_like(module.running_var)
                    momenta[module] = module.momentum
                    module.momentum = None
                    module.num_batches_tracked *= 0
            for batch in train_loader:
                x = batch['time'].to(self.device)
                self.swa_model(x)
            for module in momenta:
                module.momentum = momenta[module]

        return self.history


class SelfSupervisedTrainer:

    def __init__(self, encoder: nn.Module, msm_head: nn.Module,
                 config: dict, device: torch.device = None):
        self.encoder = encoder
        self.msm_head = msm_head
        self.config = config
        pretrain_cfg = config.get('pretraining', {})

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        self.encoder.to(self.device)
        self.msm_head.to(self.device)

        fused = self.device.type == 'cuda'
        try:
            self.optimizer = optim.AdamW(
                list(encoder.parameters()) + list(msm_head.parameters()),
                lr=pretrain_cfg.get('lr', 5e-4),
                weight_decay=1e-4,
                fused=fused,
            )
        except TypeError:
            self.optimizer = optim.AdamW(
                list(encoder.parameters()) + list(msm_head.parameters()),
                lr=pretrain_cfg.get('lr', 5e-4),
                weight_decay=1e-4,
            )
        self.epochs = pretrain_cfg.get('epochs', 50)
        self.criterion = nn.MSELoss()

    def pretrain(self, dataloader: DataLoader, save_dir: str = None) -> dict:
        print(f"\n{'=' * 60}")
        print(f"  self-supervised pretraining (Masked Signal Modeling)")
        print(f"  Epochs: {self.epochs} | device: {self.device}")
        print(f"{'=' * 60}")

        if save_dir is None:
            save_dir = os.path.join(os.path.dirname(__file__),
                                    '..', 'outputs', 'checkpoints')
        os.makedirs(save_dir, exist_ok=True)

        history = {'pretrain_loss': []}

        for epoch in range(self.epochs):
            self.encoder.train()
            self.msm_head.train()
            total_loss = 0

            for batch in dataloader:
                masked_input = batch['masked_input'].to(self.device)
                original = batch['original'].to(self.device)
                mask = batch['mask'].to(self.device)

                cnn_out = self.encoder.mscnn.forward_before_pool(masked_input)
                enhanced = self.encoder.freq_attention(cnn_out)
                pooled = self.encoder.mscnn.pool(enhanced)
                x = pooled.permute(0, 2, 1)

                if self.encoder.use_cls:
                    B = x.size(0)
                    cls = self.encoder.cls_token.expand(B, -1, -1)
                    x = torch.cat([cls, x], dim=1)

                x = self.encoder.pos_encoding(x)
                x = self.encoder.transformer_encoder(x)
                x = self.encoder.layer_norm(x)

                reconstructed = self.msm_head(x, has_cls=self.encoder.use_cls)

                mask_expanded = (1 - mask).unsqueeze(1)
                loss = self.criterion(
                    reconstructed * mask_expanded,
                    original * mask_expanded,
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.encoder.parameters()) + list(self.msm_head.parameters()),
                    1.0)
                self.optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            history['pretrain_loss'].append(avg_loss)

            print(f"  Pretrain Epoch {epoch + 1:3d}/{self.epochs} | "
                  f"Loss: {avg_loss:.6f}", flush=True)

        pretrain_path = os.path.join(save_dir, 'pretrained_encoder.pt')
        torch.save(self.encoder.state_dict(), pretrain_path)
        print(f"\n  pretraining complete, weights saved to: {pretrain_path}")

        return history