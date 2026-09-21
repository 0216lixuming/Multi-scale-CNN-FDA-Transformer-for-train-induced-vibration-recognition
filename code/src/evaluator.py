# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix,
)
from typing import Dict, List, Tuple, Optional
import json
import os
import time


class Evaluator:

    def __init__(self, config: dict):
        self.config = config
        self.sr = config['data']['sampling_rate']
        self.hop_size = config['preprocessing']['hop_size']
        self.win_size = config['preprocessing']['window_size']

    @torch.no_grad()
    def predict(self, model: nn.Module, dataloader: DataLoader,
                device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        model.eval()
        all_probs, all_labels = [], []

        for batch in dataloader:
            time_input = batch['time'].to(device)
            labels = batch['label']

            output = model(time_input)
            probs = torch.sigmoid(output['logits'].squeeze(-1)).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

        probs = np.array(all_probs)
        labels = np.array(all_labels)
        preds = (probs > 0.5).astype(int)

        return probs, preds, labels

    def window_level_metrics(self, preds: np.ndarray,
                             labels: np.ndarray,
                             probs: np.ndarray = None) -> dict:
        metrics = {
            'accuracy': accuracy_score(labels, preds),
            'precision': precision_score(labels, preds, zero_division=0),
            'recall': recall_score(labels, preds, zero_division=0),
            'f1': f1_score(labels, preds, zero_division=0),
        }

        if probs is not None:
            try:
                metrics['auroc'] = roc_auc_score(labels, probs)
                metrics['auprc'] = average_precision_score(labels, probs)
            except ValueError:
                metrics['auroc'] = 0.0
                metrics['auprc'] = 0.0

        cm = confusion_matrix(labels, preds, labels=[0, 1])
        metrics['confusion_matrix'] = cm.tolist()
        metrics['TP'] = int(cm[1, 1])
        metrics['FP'] = int(cm[0, 1])
        metrics['FN'] = int(cm[1, 0])
        metrics['TN'] = int(cm[0, 0])

        return metrics

    def event_level_metrics(self, detected_events: List[dict],
                            true_events: List[dict],
                            iou_threshold: float = 0.3) -> dict:
        if len(true_events) == 0:
            return {'event_precision': 0, 'event_recall': 0, 'event_f1': 0}

        matched_true = set()
        matched_det = set()

        for i, det in enumerate(detected_events):
            for j, true in enumerate(true_events):
                iou = self._compute_iou(det['start'], det['end'],
                                        true['start'], true['end'])
                if iou >= iou_threshold and j not in matched_true:
                    matched_true.add(j)
                    matched_det.add(i)
                    break

        n_tp = len(matched_true)
        n_det = len(detected_events)
        n_true = len(true_events)

        precision = n_tp / max(n_det, 1)
        recall = n_tp / max(n_true, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        delays = []
        boundary_errors = []
        for j in matched_true:
            true_evt = true_events[j]
            for i in matched_det:
                det_evt = detected_events[i]
                iou = self._compute_iou(det_evt['start'], det_evt['end'],
                                        true_evt['start'], true_evt['end'])
                if iou >= iou_threshold:
                    delay = (det_evt['start'] - true_evt['start']) / self.sr
                    delays.append(delay)
                    start_err = abs(det_evt['start'] - true_evt['start']) / self.sr
                    end_err = abs(det_evt['end'] - true_evt['end']) / self.sr
                    boundary_errors.append((start_err + end_err) / 2)
                    break

        return {
            'event_precision': precision,
            'event_recall': recall,
            'event_f1': f1,
            'detected_count': n_det,
            'true_count': n_true,
            'matched_count': n_tp,
            'false_alarms': n_det - n_tp,
            'missed': n_true - n_tp,
            'mean_detection_delay_sec': np.mean(delays) if delays else 0,
            'mean_boundary_error_sec': np.mean(boundary_errors) if boundary_errors else 0,
        }

    @staticmethod
    def _compute_iou(s1, e1, s2, e2) -> float:
        intersection = max(0, min(e1, e2) - max(s1, s2))
        union = max(e1, e2) - min(s1, s2)
        return intersection / max(union, 1)

    def full_evaluation(self, model: nn.Module, dataloader: DataLoader,
                        device: torch.device, model_name: str = "Model",
                        save_dir: str = None) -> dict:
        print(f"\n--- evaluation: {model_name} ---")

        t_start = time.time()
        probs, preds, labels = self.predict(model, dataloader, device)
        inference_time = time.time() - t_start

        w_metrics = self.window_level_metrics(preds, labels, probs)

        results = {
            'model_name': model_name,
            'window_metrics': w_metrics,
            'inference_time_sec': inference_time,
            'samples_per_sec': len(labels) / max(inference_time, 1e-6),
        }

        if hasattr(model, 'count_parameters'):
            results['parameters'] = model.count_parameters()

        print(f"  Accuracy:  {w_metrics['accuracy']:.4f}")
        print(f"  Precision: {w_metrics['precision']:.4f}")
        print(f"  Recall:    {w_metrics['recall']:.4f}")
        print(f"  F1 Score:  {w_metrics['f1']:.4f}")
        if 'auroc' in w_metrics:
            print(f"  AUROC:     {w_metrics['auroc']:.4f}")
            print(f"  AUPRC:     {w_metrics['auprc']:.4f}")

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            safe_name = model_name.replace(' ', '_').replace('/', '_')
            path = os.path.join(save_dir, f'eval_{safe_name}.json')
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"  results saved to: {path}")

        return results

