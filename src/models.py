"""A small relational GNN for bot detection."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.backend
from torch_geometric.nn import RGCNConv

from data import NUM_RELATIONS, PROFILE_COLS, TEXT_COLS

# PyG's segment_matmul path averages across relations; force the per-relation mean.
torch_geometric.backend.use_segment_matmul = False


class RelGNN(nn.Module):
    """Profile/text encoders -> num_layers x RGCNConv -> linear head.

    With jk=True the head reads a jumping-knowledge readout instead of the last
    layer: sum_l beta_l h^(l) over l = 0..num_layers, with beta = softmax_l(q . h^(l))
    learned per node. The weights of the last forward pass are kept in
    self.attention so we can see how much each node relies on each hop.
    """

    def __init__(self, hidden=128, num_relations=NUM_RELATIONS, dropout=0.3, num_layers=2,
                 jk=False):
        super().__init__()
        self.register_buffer("profile_cols", torch.tensor(PROFILE_COLS))
        self.register_buffer("text_cols", torch.tensor(TEXT_COLS))
        self.profile_enc = nn.Linear(len(PROFILE_COLS), hidden // 2)
        self.text_enc = nn.Linear(len(TEXT_COLS), hidden // 2)
        self.convs = nn.ModuleList(
            [RGCNConv(hidden, hidden, num_relations, aggr="mean") for _ in range(num_layers)])
        self.head = nn.Linear(hidden, 2)
        self.dropout = dropout
        self.jk = jk
        if jk:
            self.q = nn.Linear(hidden, 1, bias=False)

    def forward(self, x, edge_index, edge_type):
        h = torch.cat([
            F.leaky_relu(self.profile_enc(x[:, self.profile_cols])),
            F.leaky_relu(self.text_enc(x[:, self.text_cols])),
        ], dim=1)
        h = F.dropout(h, self.dropout, self.training)
        layers = [h]
        for conv in self.convs:
            h = F.relu(conv(h, edge_index, edge_type))
            h = F.dropout(h, self.dropout, self.training)
            layers.append(h)
        if self.jk:
            stacked = torch.stack(layers, dim=1)                  # [nodes, L + 1, hidden]
            beta = torch.softmax(self.q(stacked).squeeze(-1), dim=1)
            self.attention = beta.detach()
            h = (beta.unsqueeze(-1) * stacked).sum(dim=1)
        return self.head(h)


class MLP(nn.Module):
    """RelGNN with each RGCNConv replaced by a Linear layer (no graph)."""

    def __init__(self, hidden=128, dropout=0.3, num_layers=2):
        super().__init__()
        self.register_buffer("profile_cols", torch.tensor(PROFILE_COLS))
        self.register_buffer("text_cols", torch.tensor(TEXT_COLS))
        self.profile_enc = nn.Linear(len(PROFILE_COLS), hidden // 2)
        self.text_enc = nn.Linear(len(TEXT_COLS), hidden // 2)
        self.lins = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(num_layers)])
        self.head = nn.Linear(hidden, 2)
        self.dropout = dropout

    def forward(self, x):
        h = torch.cat([
            F.leaky_relu(self.profile_enc(x[:, self.profile_cols])),
            F.leaky_relu(self.text_enc(x[:, self.text_cols])),
        ], dim=1)
        h = F.dropout(h, self.dropout, self.training)
        for lin in self.lins:
            h = F.relu(lin(h))
            h = F.dropout(h, self.dropout, self.training)
        return self.head(h)
