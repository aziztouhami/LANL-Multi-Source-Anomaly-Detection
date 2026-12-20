
import torch
import torch.nn as nn

from src.models.checkpointing import replay_checkpoint


class ProcessTransformer(nn.Module):
    """
    Encodes process sequences and aggregates them per host.

    Inputs:
        proc_tokens:      [num_processes, sequence_length]
        proc_start_end:   [num_processes, sequence_length]
        proc_user_cat:    [num_processes, sequence_length]
        proc_pad_mask:    [num_processes, sequence_length], True = padding
        proc_scalars:     [num_processes, scalar_dim]
        proc_host_idx:    [num_processes], local host indices
        num_hosts:        number of hosts in the hourly graph

    Returns:
        host_embeddings: [num_hosts, hidden_dim]
        host_present:    [num_hosts] boolean mask
    """

    def __init__(
        self,
        vocab_size: int = 805,
        start_end_size: int = 3,
        user_cat_size: int = 8,
        scalar_dim: int = 5,
        max_length: int = 129,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        feedforward_dim: int = 256,
        dropout: float = 0.1,
        chunk_size: int = 128,
    ):
        super().__init__()

        if min(
            vocab_size,
            start_end_size,
            user_cat_size,
            scalar_dim,
            max_length,
            hidden_dim,
            num_heads,
            num_layers,
            feedforward_dim,
            chunk_size,
        ) < 1:
            raise ValueError("All dimensions, layer counts and chunk_size must be positive")

        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        self.vocab_size = vocab_size
        self.start_end_size = start_end_size
        self.user_cat_size = user_cat_size
        self.scalar_dim = scalar_dim
        self.max_length = max_length
        self.hidden_dim = hidden_dim
        self.chunk_size = chunk_size

        self.token_embedding = nn.Embedding(
            vocab_size, hidden_dim, padding_idx=0
        )
        self.start_end_embedding = nn.Embedding(
            start_end_size, hidden_dim, padding_idx=0
        )
        self.user_cat_embedding = nn.Embedding(
            user_cat_size, hidden_dim, padding_idx=0
        )
        self.position_embedding = nn.Embedding(max_length, hidden_dim)

        self.scalar_projection = nn.Sequential(
            nn.Linear(scalar_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,  # its fast path is not implemented on Apple GPUs (MPS)
        )

        self.output_norm = nn.LayerNorm(hidden_dim)

    def _transform_chunk(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run Transformer layers for one chunk."""
        return self.transformer(
            x,
            src_key_padding_mask=pad_mask,
        )

    def forward(
        self,
        proc_tokens: torch.Tensor,
        proc_start_end: torch.Tensor,
        proc_user_cat: torch.Tensor,
        proc_pad_mask: torch.Tensor,
        proc_scalars: torch.Tensor,
        proc_host_idx: torch.Tensor,
        num_hosts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if num_hosts < 0:
            raise ValueError("num_hosts cannot be negative")

        sequence_tensors = [
            proc_tokens,
            proc_start_end,
            proc_user_cat,
            proc_pad_mask,
        ]

        if any(x.ndim != 2 for x in sequence_tensors):
            raise ValueError("Sequence inputs must be 2D")

        if any(x.shape != proc_tokens.shape for x in sequence_tensors):
            raise ValueError("All sequence inputs must have matching shapes")

        num_processes, seq_len = proc_tokens.shape

        if seq_len < 1 or seq_len > self.max_length:
            raise ValueError("Invalid process sequence length")

        if proc_pad_mask.dtype != torch.bool:
            raise ValueError("proc_pad_mask must have boolean dtype")

        if proc_scalars.shape != (num_processes, self.scalar_dim):
            raise ValueError("Invalid proc_scalars shape")

        if proc_host_idx.shape != (num_processes,):
            raise ValueError("Invalid proc_host_idx shape")

        if proc_host_idx.dtype != torch.long:
            raise ValueError("proc_host_idx must have dtype torch.long")

        devices = {x.device for x in sequence_tensors}
        devices.update({proc_scalars.device, proc_host_idx.device})

        if len(devices) != 1:
            raise ValueError("All inputs must be on the same device")

        if not torch.isfinite(proc_scalars).all():
            raise ValueError("proc_scalars contain non-finite values")

        if num_processes > 0:
            if proc_pad_mask[:, 0].any():
                raise ValueError("The CLS position cannot be padding")

            if (
                proc_host_idx.min() < 0
                or proc_host_idx.max() >= num_hosts
            ):
                raise ValueError("proc_host_idx contains invalid host indices")

            if proc_tokens.min() < 0 or proc_tokens.max() >= self.vocab_size:
                raise ValueError("proc_tokens contains invalid token IDs")

            if (
                proc_start_end.min() < 0
                or proc_start_end.max() >= self.start_end_size
            ):
                raise ValueError("proc_start_end contains invalid IDs")

            if (
                proc_user_cat.min() < 0
                or proc_user_cat.max() >= self.user_cat_size
            ):
                raise ValueError("proc_user_cat contains invalid IDs")

        host_embeddings = proc_scalars.new_zeros(
            (num_hosts, self.hidden_dim)
        )
        host_present = torch.zeros(
            num_hosts,
            dtype=torch.bool,
            device=proc_tokens.device,
        )

        if num_processes == 0:
            return host_embeddings, host_present

        positions = torch.arange(
            seq_len,
            device=proc_tokens.device,
        ).unsqueeze(0)

        # Count process sequences belonging to each host.
        counts = proc_scalars.new_zeros(num_hosts)
        counts = counts.index_add(
            0,
            proc_host_idx,
            proc_scalars.new_ones(num_processes),
        )

        host_present = counts > 0

        # Group sequences of similar length so that each chunk can drop its trailing padding: real sequences
        # average ~29 of 129 positions. Padding is masked out anyway, so this only saves work.
        lengths = ((~proc_pad_mask) * (positions + 1)).amax(dim=1)
        lengths, order = torch.sort(lengths, stable=True)
        lengths = lengths.tolist()

        # Process sequences in smaller chunks to reduce peak memory.
        for start in range(0, num_processes, self.chunk_size):
            end = min(start + self.chunk_size, num_processes)
            chunk = order[start:end]
            chunk_len = lengths[end - 1]                  # longest sequence of this chunk

            tokens = proc_tokens[chunk, :chunk_len]
            start_end = proc_start_end[chunk, :chunk_len]
            user_cat = proc_user_cat[chunk, :chunk_len]
            pad_mask = proc_pad_mask[chunk, :chunk_len]
            scalars = proc_scalars[chunk]
            host_idx = proc_host_idx[chunk]

            x = (
                self.token_embedding(tokens.long())
                + self.start_end_embedding(start_end.long())
                + self.user_cat_embedding(user_cat.long())
                + self.position_embedding(positions[:, :chunk_len])
            )

            # Recompute Transformer activations during backward
            # to reduce training memory consumption.
            if self.training and torch.is_grad_enabled():
                x = replay_checkpoint(
                    self._transform_chunk,
                    x,
                    pad_mask,
                )
            else:
                x = self._transform_chunk(x, pad_mask)

            # CLS representation plus projected scalar features.
            sequence_embeddings = self.output_norm(
                x[:, 0] + self.scalar_projection(scalars)
            )

            # Aggregate this chunk's sequences into their hosts.
            host_embeddings = host_embeddings.index_add(
                0,
                host_idx,
                sequence_embeddings,
            )

        host_embeddings = host_embeddings / counts.clamp_min(1).unsqueeze(-1)

        return host_embeddings, host_present
