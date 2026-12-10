"""Neighborhood budgets: a model may only see k hops, f sampled neighbors per hop.

A budget (k, f) models the cost of classifying one account: the accounts that
must be fetched from the platform to build its k-hop sampled neighborhood.
"""
from torch_geometric.loader import NeighborLoader

ALL = -1  # NeighborLoader convention: take every neighbor

BUDGETS = [(1, 10), (2, 10), (2, ALL)]


def budget_name(k, f):
    """Format a budget for result tables.

    Args:
        k: Number of hops.
        f: Neighbors sampled per hop, or ALL.

    Returns:
        A label such as "k=2, f=10" or "k=2, f=all".
    """
    return f"k={k}, f={'all' if f == ALL else f}"


def make_loader(data, nodes, k, f, batch_size, shuffle=False):
    """NeighborLoader that samples f neighbors per node at each of k hops.

    Each batch is the union of the sampled k-hop subgraphs of `batch_size` target
    nodes. The targets come first, so their outputs are the first
    `batch.batch_size` rows of the model output.

    Args:
        data: Graph to sample from.
        nodes: Target node indices to iterate over.
        k: Number of hops.
        f: Neighbors sampled per node per hop, or ALL.
        batch_size: Number of target nodes per batch.
        shuffle: Whether to shuffle the targets every epoch.

    Returns:
        The NeighborLoader.
    """
    return NeighborLoader(data, num_neighbors=[f] * k, input_nodes=nodes,
                          batch_size=batch_size, shuffle=shuffle)


def fetch_cost(batch):
    """Distinct accounts fetched for a single target node (batch_size=1).

    Args:
        batch: A batch from a loader with batch_size=1.

    Returns:
        Number of nodes in the sampled subgraph other than the target itself.
    """
    assert batch.batch_size == 1
    return batch.num_nodes - 1
