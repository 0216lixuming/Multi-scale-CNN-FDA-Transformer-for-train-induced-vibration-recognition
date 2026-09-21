# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .freq_attention import FrequencyDomainAttention


class MultiScaleCNN(nn.Module):

    def __init__(self, kernel_sizes=(3, 7, 15, 31),
                 out_channels=32, fused_channels=64, pool_size=4):
        super().__init__()

        self.branches = nn.ModuleList()
        for ks in kernel_sizes:
            self.branches.append(nn.Sequential(
                nn.Conv1d(1, out_channels, kernel_size=ks,
                          padding=ks // 2, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.GELU(),
            ))

        total_channels = out_channels * len(kernel_sizes)

        self.fusion = nn.Sequential(
            nn.Conv1d(total_channels, fused_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(fused_channels),
            nn.GELU(),
        )

        self.pool = nn.MaxPool1d(kernel_size=pool_size, stride=pool_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused = self.forward_before_pool(x)
        pooled = self.pool(fused)
        return pooled

    def forward_before_pool(self, x: torch.Tensor) -> torch.Tensor:
        branch_outputs = [branch(x) for branch in self.branches]
        concatenated = torch.cat(branch_outputs, dim=1)
        fused = self.fusion(concatenated)
        return fused


class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('sinusoidal_pe', pe.unsqueeze(0))

        self.learnable_pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

        self.mix_weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        w = torch.sigmoid(self.mix_weight)
        pe = w * self.sinusoidal_pe[:, :seq_len] + (1 - w) * self.learnable_pe[:, :seq_len]
        return self.dropout(x + pe)


class MSFreqAttnTransformer(nn.Module):

    def __init__(self, config: dict):
        super().__init__()

        self.config = config
        model_cfg = config['model']
        cnn_cfg = model_cfg['mscnn']
        fa_cfg = model_cfg['freq_attention']
        tf_cfg = model_cfg['transformer']
        cls_cfg = model_cfg['classifier']

        win_size = config['preprocessing']['window_size']
        sr = config['data']['sampling_rate']

        self.mscnn = MultiScaleCNN(
            kernel_sizes=cnn_cfg['kernel_sizes'],
            out_channels=cnn_cfg['out_channels'],
            fused_channels=cnn_cfg['fused_channels'],
            pool_size=cnn_cfg['pool_size'],
        )

        seq_len_after_pool = win_size // cnn_cfg['pool_size']
        d_model = cnn_cfg['fused_channels']

        fa_args = dict(
            channels=d_model,
            seq_len=win_size,
            sr=sr,
            pool_factor=1,
            low_hz=config['features']['freq_prior']['low_hz'],
            high_hz=config['features']['freq_prior']['high_hz'],
            reduction=fa_cfg['reduction_ratio'],
            prior_weight=fa_cfg['prior_weight'],
        )
        self.freq_attention = FrequencyDomainAttention(**fa_args)

        self.pos_encoding = PositionalEncoding(
            d_model=d_model,
            max_len=seq_len_after_pool + 1,
            dropout=tf_cfg['dropout'],
        )

        self.use_cls = tf_cfg.get('use_cls_token', True)
        if self.use_cls:
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=tf_cfg['nhead'],
            dim_feedforward=tf_cfg['dim_feedforward'],
            dropout=tf_cfg['dropout'],
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=tf_cfg['num_layers'],
        )

        self.layer_norm = nn.LayerNorm(d_model)

        cls_layers = []
        prev_dim = d_model
        for i, (hidden_dim, drop_rate) in enumerate(
                zip(cls_cfg['hidden_dims'], cls_cfg['dropout'])):
            cls_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(drop_rate),
            ])
            prev_dim = hidden_dim
        cls_layers.append(nn.Linear(prev_dim, cls_cfg['num_classes']))
        self.classifier = nn.Sequential(*cls_layers)

        mt_cfg = model_cfg.get('multitask', {})
        self.multitask = mt_cfg.get('enabled', False)
        if self.multitask:
            n_dir = mt_cfg.get('direction_classes', 3)
            self.direction_head = nn.Sequential(
                nn.Linear(d_model, 64),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(64, n_dir),
            )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, time_input: torch.Tensor,
                freq_input: torch.Tensor = None,
                tf_input: torch.Tensor = None) -> dict:
        cnn_features = self.mscnn.forward_before_pool(time_input)

        enhanced = self.freq_attention(cnn_features)

        pooled = self.mscnn.pool(enhanced)

        x = pooled.permute(0, 2, 1)

        if self.use_cls:
            B = x.size(0)
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)

        x = self.pos_encoding(x)

        x = self.transformer_encoder(x)
        x = self.layer_norm(x)

        if self.use_cls:
            global_feat = x[:, 0, :]
        else:
            global_feat = x.mean(dim=1)

        logits = self.classifier(global_feat)

        output = {
            'logits': logits,
            'features': global_feat,
        }

        if self.multitask:
            dir_logits = self.direction_head(global_feat)
            output['direction_logits'] = dir_logits

        return output

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_attention_info(self) -> dict:
        return self.freq_attention.get_attention_weights()


class MaskedSignalModelingHead(nn.Module):

    def __init__(self, config: dict):
        super().__init__()
        model_cfg = config['model']
        d_model = model_cfg['mscnn']['fused_channels']
        win_size = config['preprocessing']['window_size']
        pool_size = model_cfg['mscnn']['pool_size']
        seq_len = win_size // pool_size

        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, pool_size),
        )
        self.seq_len = seq_len
        self.pool_size = pool_size

    def forward(self, transformer_output: torch.Tensor,
                has_cls: bool = True) -> torch.Tensor:
        if has_cls:
            x = transformer_output[:, 1:, :]
        else:
            x = transformer_output

        decoded = self.decoder(x)
        reconstructed = decoded.reshape(decoded.size(0), 1, -1)
        return reconstructed
