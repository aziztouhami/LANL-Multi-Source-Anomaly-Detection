
import torch
import torch.nn as nn

class EdgeScorer(nn.Module):
    """
    Predicts whether a directed edge exists between two hosts.

    Inputs:
        src_embeddings: [num_edges, embedding_dim]
        dst_embeddings: [num_edges, embedding_dim]

    Output:
        logits: [num_edges]
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()

        if embedding_dim < 1 or hidden_dim < 1:
            raise ValueError("Dimensions must be positive")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("Dropout must be in the range [0, 1)")

        self.embedding_dim = embedding_dim

        # Concatenate source, destination and element-wise interaction.
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        src_embeddings: torch.Tensor,
        dst_embeddings: torch.Tensor,
    ) -> torch.Tensor:

        if src_embeddings.ndim != 2 or dst_embeddings.ndim != 2:
            raise ValueError("Embeddings must be 2D tensors")

        if src_embeddings.shape != dst_embeddings.shape:
            raise ValueError("Source and destination shapes must match")

        if src_embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}"
            )

        if src_embeddings.device != dst_embeddings.device:
            raise ValueError("Both tensors must be on the same device")

        if not torch.isfinite(src_embeddings).all():
            raise ValueError("Source embeddings contain non-finite values")

        if not torch.isfinite(dst_embeddings).all():
            raise ValueError("Destination embeddings contain non-finite values")

        interaction = src_embeddings * dst_embeddings

        edge_features = torch.cat(
            [src_embeddings, dst_embeddings, interaction],
            dim=-1,
        )

        logits = self.mlp(edge_features).squeeze(-1)

        return logits
