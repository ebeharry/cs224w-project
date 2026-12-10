"""A small relational GNN for bot detection."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.backend
from torch_geometric.nn import RGCNConv

from data import NUM_RELATIONS, PROFILE_COLS, TEXT_COLS
from layer import RGTLayer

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


# Numeric and binary profile columns within PROFILE_COLS.
NUM_PROP_COLS = [3, 5, 6, 7, 9, 10, 11, 12, 13, 14]
CAT_PROP_COLS = [0, 1, 2, 4, 8, 15, 16, 17, 18, 19]


class BotRGCN(nn.Module):
    """
    This module is taken directly from https://github.com/GraphDetec/MGTAB/blob/main/models.py
    """
    def __init__(self, embedding_dimension=16, hidden_dimension=128, out_dim=2, relation_num=NUM_RELATIONS, dropout=0.3):
        super(BotRGCN, self).__init__()
        self.dropout = dropout
        self.register_buffer("num_prop_cols", torch.tensor(NUM_PROP_COLS))
        self.register_buffer("cat_prop_cols", torch.tensor(CAT_PROP_COLS))
        self.register_buffer("text_cols", torch.tensor(TEXT_COLS))

        self.linear_relu_tweet=nn.Sequential(
            nn.Linear(768, int(hidden_dimension*3/4)),
            nn.LeakyReLU()
        )
        self.linear_relu_num_prop=nn.Sequential(
            nn.Linear(10, int(hidden_dimension/8)),
            nn.LeakyReLU()
        )
        self.linear_relu_cat_prop=nn.Sequential(
            nn.Linear(10, int(hidden_dimension/8)),
            nn.LeakyReLU()
        )

        self.linear_relu_input = nn.Sequential(
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.LeakyReLU()
        )

        self.rgcn = RGCNConv(hidden_dimension, hidden_dimension, num_relations=relation_num)

        self.linear_relu_output1 = nn.Sequential(
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.LeakyReLU()
        )
        self.linear_output2 = nn.Linear(hidden_dimension, out_dim)

    def forward(self, feature, edge_index, edge_type):
        t = self.linear_relu_tweet(feature[:, self.text_cols].to(torch.float32))
        n = self.linear_relu_num_prop(feature[:, self.num_prop_cols].to(torch.float32))
        b = self.linear_relu_cat_prop(feature[:, self.cat_prop_cols].to(torch.float32))
        x = torch.cat((t, n, b), dim=1)
        x = self.linear_relu_input(x)
        x = self.rgcn(x, edge_index, edge_type)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.rgcn(x, edge_index, edge_type)
        # x = self.linear_relu_output1(x)
        x = self.linear_output2(x)

        return x

class RGT(nn.Module):
    """
    This module is taken directly from https://github.com/GraphDetec/MGTAB/blob/main/models.py
    """
    def __init__(self, args):
        super(RGT, self).__init__()

        self.linear1 = nn.Linear(args.features_num, args.hidden_dimension)
        self.RGT_layer1 = RGTLayer(num_edge_type=len(args.relation_select), in_channel=args.hidden_dimension, out_channel=args.hidden_dimension,
                                   trans_heads=args.trans_head, semantic_head=args.semantic_head, dropout=args.dropout)
        # self.RGT_layer2 = RGTLayer(num_edge_type=len(args.relation_select), in_channel=args.hidden_dimension, out_channel=args.hidden_dimension, trans_heads=args.trans_head, semantic_head=args.semantic_head, dropout=args.dropout)

        self.out1 = torch.nn.Linear(args.hidden_dimension, args.out_channel)
        self.out2 = torch.nn.Linear(args.out_channel, args.out_dim)

        self.drop = nn.Dropout(args.dropout)
        self.CELoss = nn.CrossEntropyLoss()
        self.ReLU = nn.LeakyReLU()

        self.init_weight()

    def init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.kaiming_uniform_(m.weight.data)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def forward(self, features, edge_index, edge_type):

        user_features = self.drop(self.ReLU(self.linear1(features)))
        user_features = self.ReLU(self.RGT_layer1(user_features, edge_index, edge_type))
        user_features = self.ReLU(self.RGT_layer1(user_features, edge_index, edge_type))
        user_features = self.drop(self.ReLU(self.out1(user_features)))
        x = self.out2(user_features)

        return x