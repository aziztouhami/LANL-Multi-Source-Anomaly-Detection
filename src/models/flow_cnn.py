import torch
import torch.nn as nn


class FlowCNN(nn.Module):
    """
    Encodes hourly network-flow minute bins and aggregates them per host.

    Inputs:
        flow_x:       [num_records, num_bins, input_dim]
        flow_scalars: [num_records, scalar_dim]
        flow_host_idx:[num_records], local host indices
        num_hosts:    number of hosts in the hourly graph

    Returns:
        host_embeddings: [num_hosts, hidden_dim]
        host_present:    [num_hosts] boolean mask
    """

    def __init__(
        self,
        input_dim: int = 27,
        scalar_dim: int = 3,
        num_bins: int = 60,
        conv_channels: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()

        if min(
            input_dim, scalar_dim, num_bins,
            conv_channels, hidden_dim,
        ) < 1:
            raise ValueError("All dimensions must be positive")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        self.input_dim = input_dim
        self.scalar_dim = scalar_dim
        self.num_bins = num_bins
        self.hidden_dim = hidden_dim

        self.cnn = nn.Sequential(
            nn.Conv1d(
                input_dim,
                conv_channels,
                kernel_size=5,
                padding=2,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                conv_channels,
                hidden_dim,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

        self.scalar_projection = nn.Sequential(
            nn.Linear(scalar_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        flow_x: torch.Tensor,
        flow_scalars: torch.Tensor,
        flow_host_idx: torch.Tensor,
        num_hosts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if num_hosts < 0:
            raise ValueError("num_hosts cannot be negative")

        if flow_x.ndim != 3:
            raise ValueError("flow_x must be a 3D tensor")

        num_records, num_bins, input_dim = flow_x.shape

        if num_bins != self.num_bins:
            raise ValueError(f"Expected {self.num_bins} minute bins")

        if input_dim != self.input_dim:
            raise ValueError(f"Expected input dimension {self.input_dim}")

        if not flow_x.is_floating_point():
            raise ValueError("flow_x must be floating point")

        if flow_scalars.shape != (num_records, self.scalar_dim):
            raise ValueError("Invalid flow_scalars shape")

        if flow_host_idx.shape != (num_records,):
            raise ValueError("Invalid flow_host_idx shape")

        if flow_host_idx.dtype != torch.long:
            raise ValueError("flow_host_idx must have dtype torch.long")

        devices = {
            flow_x.device,
            flow_scalars.device,
            flow_host_idx.device,
        }

        if len(devices) != 1:
            raise ValueError("All inputs must be on the same device")

        if not flow_scalars.is_floating_point():
            raise ValueError("flow_scalars must be floating point")

        if not torch.isfinite(flow_x).all():
            raise ValueError("flow_x contains non-finite values")

        if not torch.isfinite(flow_scalars).all():
            raise ValueError("flow_scalars contain non-finite values")

        if num_records > 0:
            if (
                flow_host_idx.min() < 0
                or flow_host_idx.max() >= num_hosts
            ):
                raise ValueError("flow_host_idx contains invalid host indices")

        host_embeddings = flow_scalars.new_zeros(
            (num_hosts, self.hidden_dim)
        )

        host_present = torch.zeros(
            num_hosts,
            dtype=torch.bool,
            device=flow_x.device,
        )

        if num_records == 0:
            return host_embeddings, host_present

        # Conv1d expects [records, channels, time].
        x = flow_x.float().transpose(1, 2)

        record_embeddings = self.cnn(x).squeeze(-1)

        record_embeddings = self.output_norm(
            record_embeddings + self.scalar_projection(flow_scalars)
        )

        # Aggregate multiple flow records belonging to the same host.
        host_embeddings = host_embeddings.index_add(
            0, flow_host_idx, record_embeddings
        )

        counts = flow_scalars.new_zeros(num_hosts)
        counts = counts.index_add(
            0,
            flow_host_idx,
            flow_scalars.new_ones(num_records),
        )

        host_present = counts > 0

        host_embeddings = host_embeddings / counts.clamp_min(1).unsqueeze(-1)

        return host_embeddings, host_present
