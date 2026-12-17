
import torch
import torch.nn as nn

from scripts.run_pipeline import PY


class TemporalGRU(nn.Module):
    """
    Processes chronological fused host representations.

    Inputs:
        x:       [time_steps, num_hosts, input_dim]
        present: [time_steps, num_hosts] boolean mask

    Returns:
        final_embeddings: [num_hosts, hidden_dim]
        ever_present:     [num_hosts] boolean mask

    Missing hosts retain their previous hidden state.
    Hosts never observed retain their initial zero state.
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()

        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("Dimensions must be positive")

        if num_layers < 1:
            raise ValueError("num_layers must be positive")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.cells = nn.ModuleList(
            [
                nn.GRUCell(
                    input_dim if layer == 0 else hidden_dim,
                    hidden_dim,
                )
                for layer in range(num_layers)
            ]
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        present: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if x.ndim != 3:
            raise ValueError("x must have shape [time_steps, num_hosts, input_dim]")

        if present.ndim != 2:
            raise ValueError("present must be a 2D tensor")

        if x.shape[:2] != present.shape:
            raise ValueError("x and present dimensions do not match")

        if x.shape[2] != self.input_dim:
            raise ValueError(f"Expected input dimension {self.input_dim}")

        if present.dtype != torch.bool:
            raise ValueError("present must have boolean dtype")

        if x.device != present.device:
            raise ValueError("x and present must be on the same device")

        if not torch.isfinite(x).all():
            raise ValueError("x contains non-finite values")

        time_steps, num_hosts, _ = x.shape

        states = [
            x.new_zeros((num_hosts, self.hidden_dim))
            for _ in range(self.num_layers)
        ]

        for t in range(time_steps):
            layer_input = x[t]
            active = present[t].unsqueeze(-1)

            for layer, cell in enumerate(self.cells):
                candidate = cell(layer_input, states[layer])

                states[layer] = torch.where(
                    active,
                    candidate,
                    states[layer],
                )

                layer_input = states[layer]

                if layer < self.num_layers - 1:
                    layer_input = self.dropout(layer_input)

        ever_present = present.any(dim=0)

        return states[-1], ever_present
