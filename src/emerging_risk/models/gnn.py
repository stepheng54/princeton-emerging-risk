"""Inductive GraphSAGE over the segment line graph (CLAUDE.md §7.4.1).

GraphSAGE learns an aggregation function rather than per-node embeddings, so a model trained on
Mercer-minus-Princeton can be applied to Princeton's (unseen) part of the graph. With `layers=0` the
same network is an MLP on the identical features and head: the clean "does the graph help?" ablation.

Training is full-batch on CPU: the Mercer graph is ~17k segments, small enough that neighbor sampling
(which also needs pyg-lib / torch-sparse, not installed) is unnecessary.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import SAGEConv

from emerging_risk.models.heads import N_OUTPUTS


class SageNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2, head: str = "zip"):
        super().__init__()
        self.head = head
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.convs = nn.ModuleList([SAGEConv(hidden, hidden, aggr="mean") for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Sequential(nn.Linear(hidden * (layers + 1), hidden), nn.ReLU(), nn.Linear(hidden, N_OUTPUTS[head]))
        self.log_theta = nn.Parameter(torch.zeros(())) if head == "nb" else None

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.inp(x))
        hs = [h]
        for conv, norm in zip(self.convs, self.norms):
            h = self.drop(torch.relu(norm(conv(h, edge_index)) + h))
            hs.append(h)
        return self.out(torch.cat(hs, dim=1))
