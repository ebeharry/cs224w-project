"""
This file is taken directly from https://github.com/GraphDetec/MGTAB/blob/main/layer.py

It provides the relational graph transformer layer used by models.RGT.
"""
import torch
from torch_geometric.nn import TransformerConv


def masked_edge_index(edge_index, edge_mask):
    """Keep only the edges selected by a boolean mask.

    Args:
        edge_index: Edges as (source, target) node indices, shape [2, E].
        edge_mask: Boolean mask over edges, shape [E].

    Returns:
        The selected edges, shape [2, E'].
    """
    return edge_index[:, edge_mask]


class SemanticAttention(torch.nn.Module):
    """Combine per-relation node embeddings with learned attention over relations.

    Each head scores every relation by averaging a small MLP's output over all
    nodes, turns the scores into softmax weights, and takes the weighted sum of the
    relation embeddings. The heads' results are averaged.
    """

    def __init__(self, in_channel, num_head, hidden_size=128):
        """Build one scoring MLP per attention head.

        Args:
            in_channel: Dimension of each relation embedding.
            num_head: Number of attention heads.
            hidden_size: Hidden dimension of each scoring MLP.
        """
        super(SemanticAttention, self).__init__()

        self.num_head = num_head
        self.att_layers = torch.nn.ModuleList()
        # multi-head attention
        for i in range(num_head):
            self.att_layers.append(
                torch.nn.Sequential(
                    torch.nn.Linear(in_channel, hidden_size),
                    torch.nn.Tanh(),
                    torch.nn.Linear(hidden_size, 1, bias=False))
            )

    def forward(self, z):
        """Attend over relations.

        Args:
            z: Per-relation embeddings, shape [N, num_relations, in_channel].

        Returns:
            Combined embeddings, shape [N, in_channel].
        """
        w = self.att_layers[0](z).mean(0)
        beta = torch.softmax(w, dim=0)

        beta = beta.expand((z.shape[0],) + beta.shape)
        output = (beta * z).sum(1)

        for i in range(1, self.num_head):
            w = self.att_layers[i](z).mean(0)
            beta = torch.softmax(w, dim=0)

            beta = beta.expand((z.shape[0],) + beta.shape)
            temp = (beta * z).sum(1)
            output += temp

        return output / self.num_head


class RGTLayer(torch.nn.Module):
    """Relational graph transformer layer.

    For each relation, a TransformerConv aggregates the neighbors under that
    relation, and a sigmoid gate mixes the result with the node's own features.
    SemanticAttention then combines the per-relation results into one embedding.
    """

    def __init__(self, num_edge_type, in_channel, out_channel, trans_heads, semantic_head, dropout):
        """Build one TransformerConv per relation, the gate and the semantic attention.

        Args:
            num_edge_type: Number of relations.
            in_channel: Input dimension; must equal out_channel, since the gate
                mixes the TransformerConv output with the input.
            out_channel: Output dimension.
            trans_heads: Attention heads per TransformerConv (averaged, not
                concatenated).
            semantic_head: Attention heads in SemanticAttention.
            dropout: Dropout on the TransformerConv attention weights.
        """
        super(RGTLayer, self).__init__()
        self.gate = torch.nn.Sequential(
            torch.nn.Linear(in_channel + out_channel, in_channel),
            torch.nn.Sigmoid()
        )

        self.transformer_list = torch.nn.ModuleList()
        for i in range(int(num_edge_type)):
            self.transformer_list.append(
                TransformerConv(in_channels=in_channel, out_channels=out_channel, heads=trans_heads, dropout=dropout,
                                concat=False))

        self.num_edge_type = num_edge_type
        self.semantic_attention = SemanticAttention(in_channel=out_channel, num_head=semantic_head)

    def forward(self, features, edge_index, edge_type):
        """Compute one round of relation-aware message passing.

        Args:
            features: Node features, shape [N, in_channel].
            edge_index: Edges as (source, target) node indices, shape [2, E].
            edge_type: Relation id of each edge, shape [E], as in RGCNConv.

        Returns:
            Node embeddings, shape [N, out_channel].
        """

        edge_index_list = []
        for i in range(self.num_edge_type):
            tmp = masked_edge_index(edge_index, edge_type == i)
            edge_index_list.append(tmp)

        u = self.transformer_list[0](features, edge_index_list[0].squeeze(0)).flatten(1)
        a = self.gate(torch.cat((u, features), dim=1))

        semantic_embeddings = (torch.mul(torch.tanh(u), a) + torch.mul(features, (1 - a))).unsqueeze(1)

        for i in range(1, len(edge_index_list)):
            u = self.transformer_list[i](features, edge_index_list[i].squeeze(0)).flatten(1)
            a = self.gate(torch.cat((u, features), dim=1))
            output = torch.mul(torch.tanh(u), a) + torch.mul(features, (1 - a))
            semantic_embeddings = torch.cat((semantic_embeddings, output.unsqueeze(1)), dim=1)

        return self.semantic_attention(semantic_embeddings)
