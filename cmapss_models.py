"""Clean-Room PyTorch Architectures & Asymmetric NASA PHM08 Prognostic Loss for BW-RUL-PRISM:
1. CanonicalCNNLSTM: Standard 1D-CNN + LSTM MSE baseline on C-MAPSS sequences.
2. BWRULSeqNet: GroupNorm Multi-Scale Causal Dilated WaveNet-TCN + 2-Layer BiGRU +
   Attention Pooling trained directly with Differentiable Asymmetric NASA PHM08 Prognostic Loss.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricNASALoss(nn.Module):
    """Differentiable Hybrid MSE + Smooth Asymmetric NASA PHM08 Prognostic Loss.

    Official NASA PHM08 penalizes late predictions (d = y_hat - y > 0) via exp(d/10) - 1
    and early predictions (d < 0) via exp(-d/13) - 1. We apply exact exponential curvature
    for |d| <= cap (default 40 cycles) with smooth C^1 linear continuation beyond cap so
    early training outliers never cause gradient overflow.
    """
    def __init__(self, asym_weight: float = 1.2, cap: float = 40.0):
        super().__init__()
        self.asym_weight = float(asym_weight)
        self.cap = float(cap)
        self.slope_pos = math.exp(self.cap / 10.0) / 10.0
        self.slope_neg = math.exp(self.cap / 13.0) / 13.0

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        d = pred - target
        mse = d * d
        d_pos = F.relu(d)
        d_neg = F.relu(-d)
        c_pos = torch.clamp(d_pos, max=self.cap)
        c_neg = torch.clamp(d_neg, max=self.cap)
        ex_pos = torch.expm1(c_pos / 10.0) + self.slope_pos * F.relu(d_pos - self.cap)
        ex_neg = torch.expm1(c_neg / 13.0) + self.slope_neg * F.relu(d_neg - self.cap)
        asym = ex_pos + ex_neg
        # Combine MSE (in squared-cycle units) + scaled asymmetric penalty (stronger gradient on late misses!)
        loss = mse + self.asym_weight * 12.0 * asym
        if weight is not None:
            return (loss * weight).sum() / (weight.sum() + 1e-8)
        return loss.mean()


class CanonicalCNNLSTM(nn.Module):
    """Canonical 1D-CNN + LSTM baseline for C-MAPSS RUL regression."""
    def __init__(self, in_ch: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 48, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(48, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(64, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(h)
        return F.softplus(self.head(h[:, -1, :]).squeeze(-1))


class CausalWaveNetBlock(nn.Module):
    """Strictly causal left-padded Gated Dilated WaveNet-TCN block with Squeeze-Excite."""
    def __init__(self, d_model: int, dilation: int, dropout: float = 0.15):
        super().__init__()
        self.pad = 2 * dilation
        self.norm = nn.LayerNorm(d_model)
        self.conv_f = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=dilation)
        self.conv_g = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=dilation)
        self.se = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.SiLU(),
            nn.Linear(d_model // 4, d_model),
            nn.Sigmoid(),
        )
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h = F.pad(h, (self.pad, 0))
        z = torch.tanh(self.conv_f(h)) * torch.sigmoid(self.conv_g(h))
        z = z.transpose(1, 2)
        w = self.se(z.mean(dim=1)).unsqueeze(1)
        return x + self.drop(self.proj(z * w))


class BWRULSeqNet(nn.Module):
    """BW-RUL-PRISM Deep Backbone: GroupNorm Stem + 4-Block Causal WaveNet-TCN + 2-Layer BiGRU + Attention Pool."""
    def __init__(self, in_ch: int, d_model: int = 96, dropout: float = 0.18):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, d_model, kernel_size=1),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )
        self.tcn = nn.ModuleList([
            CausalWaveNetBlock(d_model, dilation=1, dropout=dropout),
            CausalWaveNetBlock(d_model, dilation=2, dropout=dropout),
            CausalWaveNetBlock(d_model, dilation=4, dropout=dropout),
            CausalWaveNetBlock(d_model, dilation=8, dropout=dropout),
        ])
        self.bigru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.attn_w = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.tcn:
            h = blk(h)
        hg, _ = self.bigru(h)
        h = self.norm_out(h + hg)
        aw = torch.softmax(self.attn_w(h), dim=1)
        h_att = (h * aw).sum(dim=1)
        h_last = h[:, -1, :]
        h_rec = h[:, -8:, :].mean(dim=1)
        feat = torch.cat([h_last, h_att, h_rec], dim=-1)
        return F.softplus(self.head(feat).squeeze(-1))
