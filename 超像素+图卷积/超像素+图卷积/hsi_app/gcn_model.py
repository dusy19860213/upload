"""Simple two-layer GCN classifier (PyTorch)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GCN2Layer(nn.Module):
    """两层消息传递 + 分类头；首层前将 ``adj@x`` 与原始 ``x`` 按可学习系数混合，减轻过平滑。"""

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        n_classes: int,
        dropout: float = 0.2,
        *,
        msg_mix_init_logit: float = -3.0,
    ):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, n_classes)
        self.dropout = float(dropout)
        self.msg_mix_logit = nn.Parameter(torch.tensor(float(msg_mix_init_logit)))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x : (N, F)
        adj : (N, N) normalized symmetric adjacency with self-loops
        """
        x_smooth = adj @ x
        w = torch.sigmoid(self.msg_mix_logit)
        h0 = w * x_smooth + (1.0 - w) * x
        h = self.lin1(h0)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = adj @ h
        logits = self.lin2(h)
        return logits
