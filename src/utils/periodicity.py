import torch
from torch_geometric.utils import degree


def DistL2OnTorus(pos):
    """Calculate the distance between particles with periodic boundary conditions on
    [0,1)**num_dim.

    Args:
        pos (torch.Tensor): The positions of the particles. Shape (num_particles, num_dim).

    Returns:
        torch.Tensor: The distance matrix. Shape (num_particles, num_particles).
    """
    # Calculate the distance matrix without loops
    pos_expanded = pos.unsqueeze(1) - pos.unsqueeze(0)
    pos_expanded = torch.remainder(pos_expanded + 0.5, 1) - 0.5
    dist = torch.sum(pos_expanded**2, dim=-1)

    return dist


def periodic_radius_graph(pos, cutoff, max_num_neighbors=None):
    """Compute periodic radius graph for a single graph.

    Args:
        pos (torch.Tensor): [N, 3] positions.
        cutoff (float): cutoff distance.
        max_num_neighbors (int, optional): if set, keep only each node's this-many
            closest in-range neighbors instead of every pair within `cutoff`. `None`
            (the default): all pairs within `cutoff`.

    Returns:
        edge_index (torch.LongTensor): [2, num_edges] edges (indices in 0...N-1).
    """

    dist_l2_torus = DistL2OnTorus(pos) / (cutoff**2)
    in_range = (dist_l2_torus < 1) & (dist_l2_torus > 0)

    if max_num_neighbors is None:
        edges = torch.stack(torch.where(in_range), dim=1)
        edge_index = edges.swapaxes(-1, -2)
        return edge_index

    n = pos.size(0)
    k = min(max_num_neighbors, n - 1) if n > 1 else 0
    if k <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)

    # per-row (per-source-node) top-k closest in-range neighbors; this makes the
    # resulting graph directed in general (i keeping j as a neighbor doesn't imply
    # j keeps i), which is standard for k-NN-style graphs.
    masked_dist = dist_l2_torus.masked_fill(~in_range, float("inf"))
    topk_dist, topk_col = torch.topk(masked_dist, k, dim=1, largest=False)
    valid = torch.isfinite(topk_dist)

    row = torch.arange(n, device=pos.device).unsqueeze(1).expand(-1, k)
    edge_index = torch.stack([row[valid], topk_col[valid]], dim=0)

    return edge_index


def periodic_radius_graph_batch(pos, cutoff, batch, max_num_neighbors=None):
    """Compute a periodic radius graph on batched data.

    Args:
        pos (torch.Tensor): [N_total, 3] concatenated positions.
        cutoff (float): cutoff distance.
        batch (torch.LongTensor): [N_total] vector assigning each atom to a graph (0,...,B-1).
        max_num_neighbors (int, optional): see `periodic_radius_graph`. `None` (the
            default): all pairs within `cutoff`.

    Returns:
        edge_index (torch.LongTensor): [2, num_edges_total] combined edge indices.
    """
    if pos.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)

    bs = int(batch.max().item()) + 1
    counts = torch.bincount(batch, minlength=bs)
    if torch.all(counts == counts[0]):
        # Fast path: every graph in this batch has the same N -- true for every
        # sampling/inference call (net.sample(), mala_corrector_step, etc.) and for most
        # but not all training batches (some datasets draw a different N per config and
        # shuffle across configs, so a training batch can legitimately mix N values --
        # fall back to the per-graph loop below in that case).
        return _periodic_radius_graph_batch_vectorized(
            pos, cutoff, bs, int(counts[0].item()), max_num_neighbors
        )
    return _periodic_radius_graph_batch_loop(pos, cutoff, batch, max_num_neighbors)


def _periodic_radius_graph_batch_vectorized(pos, cutoff, bs, n, max_num_neighbors=None):
    """Same result as `_periodic_radius_graph_batch_loop`, vectorized across the batch
    dimension in one shot instead of a Python loop over graphs -- only valid when every
    graph in the batch has exactly `n` atoms."""
    pos_r = pos.view(bs, n, 3)
    diff = pos_r.unsqueeze(2) - pos_r.unsqueeze(1)  # (B, n, n, 3)
    diff = torch.remainder(diff + 0.5, 1.0) - 0.5
    dist2 = (diff**2).sum(-1) / (cutoff**2)  # (B, n, n)
    eye = torch.eye(n, device=pos.device, dtype=torch.bool).unsqueeze(0)
    in_range = (dist2 < 1) & (~eye)

    if max_num_neighbors is None:
        b_idx = torch.arange(bs, device=pos.device).view(bs, 1, 1).expand(-1, n, n)
        row_idx = torch.arange(n, device=pos.device).view(1, n, 1).expand(bs, -1, n)
        col_idx = torch.arange(n, device=pos.device).view(1, 1, n).expand(bs, n, -1)
        row = (b_idx * n + row_idx)[in_range]
        col = (b_idx * n + col_idx)[in_range]
        return torch.stack([row, col], dim=0)

    k = min(max_num_neighbors, n - 1) if n > 1 else 0
    if k <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)
    masked = dist2.masked_fill(~in_range, float("inf"))
    topk_dist, topk_col = torch.topk(masked, k, dim=-1, largest=False)  # (B, n, k)
    valid = torch.isfinite(topk_dist)
    b_idx = torch.arange(bs, device=pos.device).view(bs, 1, 1).expand(-1, n, k)
    row_idx = torch.arange(n, device=pos.device).view(1, n, 1).expand(bs, -1, k)
    row = (b_idx * n + row_idx)[valid]
    col = (b_idx * n + topk_col)[valid]
    return torch.stack([row, col], dim=0)


def _periodic_radius_graph_batch_loop(pos, cutoff, batch, max_num_neighbors=None):
    """Fallback for batches that mix graphs of different N: one call to
    `periodic_radius_graph` per graph, Python loop over graphs."""
    unique_batches = batch.unique(sorted=True)
    edge_index_list = []
    offset = 0  # tracks index offset for each graph

    for b in unique_batches:
        mask = batch == b
        pos_b = pos[mask]  # positions for graph b, shape [N_b, 3]
        # Use the single-graph function:
        edge_index_b = periodic_radius_graph(pos_b, cutoff, max_num_neighbors=max_num_neighbors)
        # Adjust indices by the current offset:
        edge_index_list.append(edge_index_b + offset)
        offset += pos_b.size(0)

    edge_index = torch.cat(edge_index_list, dim=1)
    return edge_index


def torus_relative_vector(pos_i, pos_j):
    # Compute the initial difference between the points.
    diff = pos_i - pos_j

    # Adjust differences to account for periodic boundaries.
    # This maps differences to the interval (-0.5, 0.5]
    diff = torch.remainder(diff + 0.5, 1.0) - 0.5

    return diff

