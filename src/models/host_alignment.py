
import torch


def align_host_embeddings(
    node_embeddings: torch.Tensor,
    union_idx: torch.Tensor,
    num_union_hosts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Align embeddings from one historical hour to comp_union.

    Args:
        node_embeddings: [num_present_hosts, embedding_dim]
        union_idx: [num_present_hosts], positions in comp_union
        num_union_hosts: number of hosts in comp_union

    Returns:
        aligned: [num_union_hosts, embedding_dim]
        present: [num_union_hosts] boolean mask
    """
    if node_embeddings.ndim != 2:
        raise ValueError("node_embeddings must be 2D")

    if union_idx.ndim != 1:
        raise ValueError("union_idx must be 1D")

    if union_idx.dtype != torch.long:
        raise ValueError("union_idx must have dtype torch.long")

    if node_embeddings.shape[0] != union_idx.shape[0]:
        raise ValueError("Embedding count and union index count differ")

    if num_union_hosts < 0:
        raise ValueError("num_union_hosts cannot be negative")

    if not torch.isfinite(node_embeddings).all():
        raise ValueError("node_embeddings contain non-finite values")

    indices = union_idx.to(node_embeddings.device)

    if indices.numel() > 0:
        if indices.min() < 0 or indices.max() >= num_union_hosts:
            raise ValueError("union_idx contains invalid indices")

        if torch.unique(indices).numel() != indices.numel():
            raise ValueError("union_idx contains duplicate indices")

    aligned = node_embeddings.new_zeros(
        (num_union_hosts, node_embeddings.shape[1])
    )
    present = torch.zeros(
        num_union_hosts,
        dtype=torch.bool,
        device=node_embeddings.device,
    )

    aligned = aligned.index_copy(0, indices, node_embeddings)
    present[indices] = True

    return aligned, present
