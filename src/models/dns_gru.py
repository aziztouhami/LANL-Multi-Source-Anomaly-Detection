import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class DNSGRU(nn.Module):
    """
    Encodes chronological DNS lookup sequences and aggregates them per host.

    Inputs:
        dns_tokens:    [num_sequences, sequence_length]
        dns_pad_mask:  [num_sequences, sequence_length], True = padding
        dns_scalars:   [num_sequences, scalar_dim]
        dns_host_idx:  [num_sequences], local host indices
        num_hosts:     number of hosts in the hourly graph

    Returns:
        host_embeddings: [num_hosts, hidden_dim]
        host_present:    [num_hosts] boolean mask
    """

    def __init__(
        self,
        vocab_size: int = 561,
        scalar_dim: int = 3,
        max_length: int = 33,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()

        if min(vocab_size, scalar_dim, max_length, hidden_dim) < 1:
            raise ValueError("All dimensions must be positive")

        if hidden_dim % 2 != 0:
            raise ValueError("hidden_dim must be divisible by 2")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        self.vocab_size = vocab_size
        self.scalar_dim = scalar_dim
        self.max_length = max_length
        self.hidden_dim = hidden_dim

        self.token_embedding = nn.Embedding(
            vocab_size,
            hidden_dim,
            padding_idx=0,
        )

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(dropout)

        self.scalar_projection = nn.Sequential(
            nn.Linear(scalar_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        dns_tokens: torch.Tensor,
        dns_pad_mask: torch.Tensor,
        dns_scalars: torch.Tensor,
        dns_host_idx: torch.Tensor,
        num_hosts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if num_hosts < 0:
            raise ValueError("num_hosts cannot be negative")

        if dns_tokens.ndim != 2 or dns_pad_mask.ndim != 2:
            raise ValueError("Sequence inputs must be 2D")

        if dns_tokens.shape != dns_pad_mask.shape:
            raise ValueError("Token and padding mask shapes must match")

        num_sequences, seq_len = dns_tokens.shape

        if seq_len < 1 or seq_len > self.max_length:
            raise ValueError("Invalid DNS sequence length")

        if dns_pad_mask.dtype != torch.bool:
            raise ValueError("dns_pad_mask must have boolean dtype")

        if dns_scalars.shape != (num_sequences, self.scalar_dim):
            raise ValueError("Invalid dns_scalars shape")

        if dns_host_idx.shape != (num_sequences,):
            raise ValueError("Invalid dns_host_idx shape")

        if dns_host_idx.dtype != torch.long:
            raise ValueError("dns_host_idx must have dtype torch.long")

        devices = {
            dns_tokens.device,
            dns_pad_mask.device,
            dns_scalars.device,
            dns_host_idx.device,
        }

        if len(devices) != 1:
            raise ValueError("All inputs must be on the same device")

        if not torch.isfinite(dns_scalars).all():
            raise ValueError("dns_scalars contain non-finite values")

        if num_sequences > 0:
            if dns_pad_mask[:, 0].any():
                raise ValueError("The CLS position cannot be padding")

            if (
                dns_host_idx.min() < 0
                or dns_host_idx.max() >= num_hosts
            ):
                raise ValueError("dns_host_idx contains invalid host indices")

            if dns_tokens.min() < 0 or dns_tokens.max() >= self.vocab_size:
                raise ValueError("dns_tokens contain invalid token IDs")

        host_embeddings = dns_scalars.new_zeros(
            (num_hosts, self.hidden_dim)
        )

        host_present = torch.zeros(
            num_hosts,
            dtype=torch.bool,
            device=dns_tokens.device,
        )

        if num_sequences == 0:
            return host_embeddings, host_present

        lengths = (~dns_pad_mask).sum(dim=1)

        if (lengths == 0).any():
            raise ValueError("Every DNS sequence must contain a valid token")

        x = self.token_embedding(dns_tokens.long())
        x = self.dropout(x)

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        packed_output, _ = self.gru(packed)

        output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=seq_len,
        )

        # Mean-pool only valid sequence positions, including CLS.
        valid_mask = (~dns_pad_mask).unsqueeze(-1)

        output = output.masked_fill(~valid_mask, 0.0)

        sequence_embeddings = output.sum(dim=1) / lengths.to(
            output.dtype
        ).unsqueeze(-1)

        sequence_embeddings = self.output_norm(
            sequence_embeddings
            + self.scalar_projection(dns_scalars)
        )

        # Aggregate multiple DNS sequences belonging to each host.
        host_embeddings = host_embeddings.index_add(
            0, dns_host_idx, sequence_embeddings
        )

        counts = dns_scalars.new_zeros(num_hosts)
        counts = counts.index_add(
            0,
            dns_host_idx,
            dns_scalars.new_ones(num_sequences),
        )

        host_present = counts > 0

        host_embeddings = host_embeddings / counts.clamp_min(1).unsqueeze(-1)

        return host_embeddings, host_present
