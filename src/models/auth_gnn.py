
import torch
import torch.nn as nn
import torch.nn.functional as F


from torch_geometric.nn import GINEConv


class AuthGNN(nn.Module):
    """
    Edge-aware GNN for hourly authentication graphs.

    Inputs:
        node_x:    [num_nodes, 26]
        edge_index:[2, num_edges] (local node indices)
        edge_attr: [num_edges, 28]

    Output:
        node_embeddings: [num_nodes, hidden_dim]
    """

    def __init__(
        self,
        node_dim: int = 26,
        edge_dim: int = 28,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        if node_dim < 1 or edge_dim < 1 or hidden_dim < 1:
            raise ValueError("Feature dimensions must be positive")

        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")



        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        # Convert the original node features into embeddings.
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Edge-aware message-passing layers.
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

            self.convs.append(
                GINEConv(
                    nn=mlp,
                    edge_dim=edge_dim,
                    train_eps=True,
                )
            )

            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:

        # Validate input dimensions.
        if node_x.ndim != 2 or node_x.shape[1] != self.node_dim:
            raise ValueError(
                f"Expected node_x [N, {self.node_dim}], "
                f"received {tuple(node_x.shape)}"
            )

        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E]")

        if edge_attr.ndim != 2 or edge_attr.shape[1] != self.edge_dim:
            raise ValueError(
                f"Expected edge_attr [E, {self.edge_dim}], "
                f"received {tuple(edge_attr.shape)}"
            )

        if edge_index.shape[1] != edge_attr.shape[0]:
            raise ValueError("edge_index and edge_attr edge counts differ")
        # Validate edge index type.
        if edge_index.dtype != torch.long:
            raise ValueError("edge_index must have dtype torch.long")

        # Validate devices.
        if node_x.device != edge_index.device or node_x.device != edge_attr.device:
            raise ValueError("All input tensors must be on the same device")

        # Validate edge indices.
        if edge_index.numel() > 0:
            if edge_index.min() < 0 or edge_index.max() >= node_x.shape[0]:
                raise ValueError("edge_index contains invalid node indices")

        # Validate finite feature values.
        if not torch.isfinite(node_x).all():
            raise ValueError("node_x contains NaN or infinite values")

        if not torch.isfinite(edge_attr).all():
            raise ValueError("edge_attr contains NaN or infinite values")
        if node_x.shape[0] == 0:
            return node_x.new_empty((0, self.hidden_dim))
        # Encode node features.
        h = self.node_encoder(node_x.float())

        # Apply edge-aware message passing.
        for conv, norm in zip(self.convs, self.norms):
            messages = conv(h, edge_index, edge_attr.float())

            # Residual connection, activation and normalization.
            h = norm(
                h + F.dropout(
                    F.relu(messages),
                    p=self.dropout,
                    training=self.training,
                )
            )

        return h
