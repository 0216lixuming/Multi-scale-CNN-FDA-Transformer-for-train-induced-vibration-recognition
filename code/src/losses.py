# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0,
                 label_smoothing: float = 0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.squeeze(-1))
        targets_float = targets.float()

        if self.label_smoothing > 0:
            targets_float = targets_float * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        bce = F.binary_cross_entropy_with_logits(
            logits.squeeze(-1), targets_float, reduction='none'
        )

        p_t = probs * targets_float + (1 - probs) * (1 - targets_float)
        focal_weight = (1 - p_t) ** self.gamma

        alpha_t = self.alpha * targets_float + (1 - self.alpha) * (1 - targets_float)

        loss = alpha_t * focal_weight * bce
        return loss.mean()


class DiceLoss(nn.Module):

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.squeeze(-1))
        targets_float = targets.float()
        intersection = (probs * targets_float).sum()
        dice = (2. * intersection + self.smooth) / (
                probs.sum() + targets_float.sum() + self.smooth
        )
        return 1 - dice


class CenterLoss(nn.Module):

    def __init__(self, num_classes: int = 2, feat_dim: int = 64):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))
        nn.init.xavier_uniform_(self.centers)

    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        batch_centers = self.centers[targets]
        loss = F.mse_loss(features, batch_centers)
        return loss


class CompositeLoss(nn.Module):

    def __init__(self, config: dict):
        super().__init__()
        loss_cfg = config['training']['loss']
        model_cfg = config['model']

        self.focal = FocalLoss(
            alpha=loss_cfg['focal_alpha'],
            gamma=loss_cfg['focal_gamma'],
            label_smoothing=config['training'].get('label_smoothing', 0.0),
        )
        self.dice = DiceLoss()
        self.center = CenterLoss(
            num_classes=2,
            feat_dim=model_cfg['transformer']['d_model'],
        )

        self.dice_weight = loss_cfg['dice_weight']
        self.center_weight = loss_cfg['center_weight']
        self.direction_weight = loss_cfg.get('direction_weight', 0.0)

        self.direction_loss = nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, 2.0, 2.0])
        ) if self.direction_weight > 0 else None

    def forward(self, output: dict, targets: torch.Tensor,
                directions: torch.Tensor = None) -> dict:
        logits = output['logits']
        features = output['features']

        l_focal = self.focal(logits, targets)
        l_dice = self.dice(logits, targets)
        l_center = self.center(features, targets)

        total = l_focal + self.dice_weight * l_dice + self.center_weight * l_center

        losses = {
            'focal': l_focal.item(),
            'dice': l_dice.item(),
            'center': l_center.item(),
        }

        if (self.direction_weight > 0 and 'direction_logits' in output
                and directions is not None):
            dir_logits = output['direction_logits']
            if self.direction_loss.weight.device != dir_logits.device:
                self.direction_loss.weight = self.direction_loss.weight.to(dir_logits.device)
            l_dir = self.direction_loss(dir_logits, directions)
            total = total + self.direction_weight * l_dir
            losses['direction'] = l_dir.item()

        losses['total'] = total.item()
        return total, losses

