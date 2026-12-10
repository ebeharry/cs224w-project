"""Bot-detection models on MGTAB: RelGNN, its no-graph MLP twin, BotRGCN and RGT.

Every model maps the 788 input features of each account (20 profile features,
then a 768-dim tweet-text embedding) to two logits (human, bot). The graph models
also take the account graph as edge_index and edge_type, where edge_type holds
each edge's relation id (see data.RELATIONS).

RelGNN and MLP are ours. BotRGCN and RGT are the MGTAB reference models.
"""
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
    """Relational GNN: profile/text encoders -> num_layers x RGCNConv -> linear head.

    The profile and text features are encoded separately into halves of the hidden
    vector, so the 768 text columns cannot drown out the 20 profile columns. Each
    RGCNConv layer then adds, for every relation, the mean of the account's
    neighbors under that relation (with one weight matrix per relation) to a
    transform of the account itself.
    """

    def __init__(self, hidden=128, num_relations=NUM_RELATIONS, dropout=0.3, num_layers=2):
        """Build the encoders, relational layers and classification head.

        Args:
            hidden: Hidden dimension; must be even, since profile and text
                encoders each produce hidden // 2 features.
            num_relations: Number of edge types.
            dropout: Dropout probability after the encoders and each layer.
            num_layers: Number of RGCNConv layers, i.e. hops of message passing.
        """
        super().__init__()
        self.register_buffer("profile_cols", torch.tensor(PROFILE_COLS))
        self.register_buffer("text_cols", torch.tensor(TEXT_COLS))
        self.profile_enc = nn.Linear(len(PROFILE_COLS), hidden // 2)
        self.text_enc = nn.Linear(len(TEXT_COLS), hidden // 2)
        self.convs = nn.ModuleList(
            [RGCNConv(hidden, hidden, num_relations, aggr="mean") for _ in range(num_layers)])
        self.head = nn.Linear(hidden, 2)
        self.dropout = dropout

    def forward(self, x, edge_index, edge_type):
        """Compute logits for every node in the (sub)graph.

        Args:
            x: Node features, shape [N, 788].
            edge_index: Edges as (source, target) node indices, shape [2, E].
            edge_type: Relation id of each edge, shape [E].

        Returns:
            Logits of shape [N, 2].
        """
        h = torch.cat([
            F.leaky_relu(self.profile_enc(x[:, self.profile_cols])),
            F.leaky_relu(self.text_enc(x[:, self.text_cols])),
        ], dim=1)
        h = F.dropout(h, self.dropout, self.training)
        for conv in self.convs:
            h = F.relu(conv(h, edge_index, edge_type))
            h = F.dropout(h, self.dropout, self.training)
        return self.head(h)


class MLP(nn.Module):
    """RelGNN with each RGCNConv replaced by a Linear layer (no graph)."""

    def __init__(self, hidden=128, dropout=0.3, num_layers=2):
        """Build the encoders, hidden layers and classification head.

        Args:
            hidden: Hidden dimension; must be even, as in RelGNN.
            dropout: Dropout probability after the encoders and each layer.
            num_layers: Number of hidden Linear layers.
        """
        super().__init__()
        self.register_buffer("profile_cols", torch.tensor(PROFILE_COLS))
        self.register_buffer("text_cols", torch.tensor(TEXT_COLS))
        self.profile_enc = nn.Linear(len(PROFILE_COLS), hidden // 2)
        self.text_enc = nn.Linear(len(TEXT_COLS), hidden // 2)
        self.lins = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(num_layers)])
        self.head = nn.Linear(hidden, 2)
        self.dropout = dropout

    def forward(self, x):
        """Compute logits for every account from its own features only.

        Args:
            x: Account features, shape [N, 788].

        Returns:
            Logits of shape [N, 2].
        """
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
    """BotRGCN, taken from https://github.com/GraphDetec/MGTAB/blob/main/models.py

    Text, numeric-profile and binary-profile features are encoded separately,
    concatenated, and passed through one RGCNConv layer applied twice with the same
    weights (two hops), followed by a linear head.
    """

    def __init__(self, hidden_dimension=128, out_dim=2, relation_num=NUM_RELATIONS,
                 dropout=0.3):
        """Build the encoders, the shared RGCNConv layer and the head.

        Args:
            hidden_dimension: Hidden dimension.
            out_dim: Number of output classes.
            relation_num: Number of edge types.
            dropout: Dropout probability between the two RGCNConv applications.
        """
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

        # Not used in forward. Creating it draws from the random number generator, so
        # it fixes the initial weights of linear_output2, which is created after it.
        self.linear_relu_output1 = nn.Sequential(
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.LeakyReLU()
        )
        self.linear_output2 = nn.Linear(hidden_dimension, out_dim)

    def forward(self, feature, edge_index, edge_type):
        """Compute logits for every node in the (sub)graph.

        Args:
            feature: Node features, shape [N, 788].
            edge_index: Edges as (source, target) node indices, shape [2, E].
            edge_type: Relation id of each edge, shape [E].

        Returns:
            Logits of shape [N, out_dim].
        """
        t = self.linear_relu_tweet(feature[:, self.text_cols].to(torch.float32))
        n = self.linear_relu_num_prop(feature[:, self.num_prop_cols].to(torch.float32))
        b = self.linear_relu_cat_prop(feature[:, self.cat_prop_cols].to(torch.float32))
        x = torch.cat((t, n, b), dim=1)
        x = self.linear_relu_input(x)
        # The same RGCNConv layer (shared weights) is applied twice, as in MGTAB.
        x = self.rgcn(x, edge_index, edge_type)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.rgcn(x, edge_index, edge_type)
        x = self.linear_output2(x)

        return x

class RGT(nn.Module):
    """RGT, taken from https://github.com/GraphDetec/MGTAB/blob/main/models.py

    A linear input layer, one relational graph transformer layer (layer.RGTLayer)
    applied twice with the same weights, and a two-layer output head.
    """

    def __init__(self, args):
        """Build the input layer, the shared RGT layer and the output head.

        Args:
            args: Namespace with features_num, hidden_dimension, relation_select
                (list of relation ids), trans_head, semantic_head, dropout,
                out_channel and out_dim; see run_gnn.RGT_ARGS.
        """
        super(RGT, self).__init__()

        self.linear1 = nn.Linear(args.features_num, args.hidden_dimension)
        self.RGT_layer1 = RGTLayer(num_edge_type=len(args.relation_select), in_channel=args.hidden_dimension, out_channel=args.hidden_dimension,
                                   trans_heads=args.trans_head, semantic_head=args.semantic_head, dropout=args.dropout)

        self.out1 = torch.nn.Linear(args.hidden_dimension, args.out_channel)
        self.out2 = torch.nn.Linear(args.out_channel, args.out_dim)

        self.drop = nn.Dropout(args.dropout)
        self.ReLU = nn.LeakyReLU()

        self.init_weight()

    def init_weight(self):
        """Re-initialize every Linear layer with Kaiming-uniform weights and zero bias."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.kaiming_uniform_(m.weight.data)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def forward(self, features, edge_index, edge_type):
        """Compute logits for every node in the (sub)graph.

        Args:
            features: Node features, shape [N, 788].
            edge_index: Edges as (source, target) node indices, shape [2, E].
            edge_type: Relation id of each edge, shape [E].

        Returns:
            Logits of shape [N, out_dim].
        """
        user_features = self.drop(self.ReLU(self.linear1(features)))
        # The same RGT layer (shared weights) is applied twice, as in MGTAB.
        user_features = self.ReLU(self.RGT_layer1(user_features, edge_index, edge_type))
        user_features = self.ReLU(self.RGT_layer1(user_features, edge_index, edge_type))
        user_features = self.drop(self.ReLU(self.out1(user_features)))
        x = self.out2(user_features)

        return x
