import torch
import torch.nn as nn


class MultiSourceFusion(nn.Module):
    """
    Fuses aligned host embeddings from authentication, process,
    network-flow, and DNS encoders.

    Inputs:
        source_embeddings: [num_hosts, 4, input_dim]
        source_masks:      [num_hosts, 4] boolean mask

    Source order:
        auth, proc, flows, dns

    Output:
        fused_embeddings: [num_hosts, hidden_dim]

    Hosts with no available sources receive zero embeddings.
    """

    def __init__(
        self,
        input_dim: int = 128,
        num_sources: int = 4,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()

        if input_dim < 1 or hidden_dim < 1 or num_sources < 1:
            raise ValueError("Dimensions and num_sources must be positive")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        self.input_dim = input_dim
        self.num_sources = num_sources

        combined_dim = num_sources * input_dim + num_sources

        self.mlp = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        source_embeddings: torch.Tensor,
        source_masks: torch.Tensor,
    ) -> torch.Tensor:

        if source_embeddings.ndim != 3:
            raise ValueError(
                "source_embeddings must have shape [num_hosts, num_sources, input_dim]"
            )

        if source_masks.ndim != 2:
            raise ValueError("source_masks must be 2D")

        if source_embeddings.shape[:2] != source_masks.shape:
            raise ValueError("Embedding and mask dimensions do not match")

        if source_embeddings.shape[1] != self.num_sources:
            raise ValueError(f"Expected {self.num_sources} sources")

        if source_embeddings.shape[2] != self.input_dim:
            raise ValueError(f"Expected input dimension {self.input_dim}")

        if source_masks.dtype != torch.bool:
            raise ValueError("source_masks must have boolean dtype")

        if source_embeddings.device != source_masks.device:
            raise ValueError("Embeddings and masks must be on the same device")

        if not torch.isfinite(source_embeddings).all():
            raise ValueError("source_embeddings contain non-finite values")

        masked_embeddings = source_embeddings * source_masks.unsqueeze(-1)

        combined = torch.cat(
            [
                masked_embeddings.flatten(start_dim=1),
                source_masks.to(source_embeddings.dtype),
            ],
            dim=-1,
        )

        fused = self.mlp(combined)

        has_source = source_masks.any(dim=1, keepdim=True)

        return fused * has_source.to(fused.dtype)
