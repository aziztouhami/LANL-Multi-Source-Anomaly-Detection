import torch
import torch.nn as nn

from src.models.auth_gnn import AuthGNN
from src.models.checkpointing import replay_checkpoint
from src.models.process_transformer import ProcessTransformer
from src.models.flow_cnn import FlowCNN
from src.models.dns_gru import DNSGRU
from src.models.host_alignment import align_host_embeddings
from src.models.fusion import MultiSourceFusion
from src.models.temporal_gru import TemporalGRU
from src.models.edge_scorer import EdgeScorer


class MultiSourceModel(nn.Module):
    """
    Complete multi-source temporal edge prediction model.

    Architecture:
        AuthGNN -----------\
        ProcessTransformer \
        FlowCNN ------------> MultiSourceFusion
        DNSGRU ------------/         |
                                     v
                                TemporalGRU
                                     |
                                     v
                                  EdgeScorer

    Input:
        One TemporalEdgeDataset sample.

    The model uses historical context features and target candidate
    edge indices only. It never reads target labels or target features.

    Output logits are "how likely is this edge to exist at hour t".
    The anomaly score of an edge is the opposite: -logit (unlikely = suspicious).
    """

    SOURCES = ("auth", "proc", "flows", "dns")       # column order of host_masks and of the fusion input

    def __init__(self, config: dict):
        super().__init__()

        # Ablation knob: config["sources"] lists the sources the model may use (default: all four).
        # A disabled source has no encoder; it is treated as absent for every host (mask False, zero embedding).
        self.sources = tuple(config.get("sources") or self.SOURCES)
        unknown = set(self.sources) - set(self.SOURCES)
        if unknown or not self.sources:
            raise ValueError(f"sources must be a non-empty subset of {self.SOURCES}, got {self.sources}")
        self.register_buffer("enabled", torch.tensor([s in self.sources for s in self.SOURCES]), persistent=False)

        self.auth_encoder = AuthGNN(**config["auth"]) if "auth" in self.sources else None
        self.process_encoder = ProcessTransformer(**config["process"]) if "proc" in self.sources else None
        self.flow_encoder = FlowCNN(**config["flows"]) if "flows" in self.sources else None
        self.dns_encoder = DNSGRU(**config["dns"]) if "dns" in self.sources else None

        self.checkpoint_hours = True      # training only: trade compute for memory (see forward)

        self.fusion = MultiSourceFusion(**config["fusion"])
        self.temporal = TemporalGRU(**config["temporal"])
        self.edge_scorer = EdgeScorer(**config["edge_scorer"])

    def encode_hour(self, hour) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Steps 1-5 for ONE context hour, in that hour's local host order.

        Returns:
            fused:   [num_hosts, hidden_dim] one embedding per host
            present: [num_hosts] boolean, host has at least one source

        Fusion works host by host, so fusing here (local order) and aligning
        afterwards gives the same result as aligning every source first.
        This lets inference encode each hour once and reuse it (hour_cache).
        """
        num_hosts = hour.node_x.shape[0]
        dim = self.fusion.input_dim
        zeros = hour.node_x.new_zeros(num_hosts, dim)
        absent = torch.zeros(num_hosts, dtype=torch.bool, device=hour.node_x.device)

        # 1. Authentication graph encoder (its presence is given by the dataset mask).
        if self.auth_encoder is not None:
            auth_embeddings = self.auth_encoder(
                node_x=hour.node_x,
                edge_index=hour.edge_index,
                edge_attr=hour.edge_attr,
            )
        else:
            auth_embeddings = zeros

        # 2. Process sequence encoder.
        if self.process_encoder is not None:
            process_embeddings, process_present = self.process_encoder(
                proc_tokens=hour.proc_tokens,
                proc_start_end=hour.proc_start_end,
                proc_user_cat=hour.proc_user_cat,
                proc_pad_mask=hour.proc_pad_mask,
                proc_scalars=hour.proc_scalars,
                proc_host_idx=hour.proc_host_idx,
                num_hosts=num_hosts,
            )
        else:
            process_embeddings, process_present = zeros, absent

        # 3. Network flow encoder.
        if self.flow_encoder is not None:
            flow_embeddings, flow_present = self.flow_encoder(
                flow_x=hour.flow_x,
                flow_scalars=hour.flow_scalars,
                flow_host_idx=hour.flow_host_idx,
                num_hosts=num_hosts,
            )
        else:
            flow_embeddings, flow_present = zeros, absent

        # 4. DNS sequence encoder.
        if self.dns_encoder is not None:
            dns_embeddings, dns_present = self.dns_encoder(
                dns_tokens=hour.dns_tokens,
                dns_pad_mask=hour.dns_pad_mask,
                dns_scalars=hour.dns_scalars,
                dns_host_idx=hour.dns_host_idx,
                num_hosts=num_hosts,
            )
        else:
            dns_embeddings, dns_present = zeros, absent

        # Dataset masks are authoritative for source availability; disabled sources are switched off.
        # Columns: auth, proc, flows, dns.
        expected_masks = hour.host_masks & self.enabled

        encoder_masks = torch.stack(
            [
                expected_masks[:, 0],
                process_present,
                flow_present,
                dns_present,
            ],
            dim=1,
        )

        if not torch.equal(encoder_masks, expected_masks):
            raise RuntimeError(
                f"Source presence mismatch in historical hour {hour.hour}"
            )

        # [num_hosts, 4, hidden_dim]
        source_tensor = torch.stack(
            [
                auth_embeddings,
                process_embeddings,
                flow_embeddings,
                dns_embeddings,
            ],
            dim=1,
        )

        # 5. Fuse the four sources for each host.
        fused = self.fusion(
            source_embeddings=source_tensor,
            source_masks=expected_masks,
        )

        return fused, expected_masks.any(dim=1)

    def forward(self, sample: dict, hour_cache: dict | None = None) -> dict:
        """
        hour_cache: optional {hour: (fused, present)} reused across samples.
        Inference only: consecutive target hours share 23 of their 24
        context hours, so scoring encodes each hour once instead of 24 times.
        """
        if hour_cache is not None and torch.is_grad_enabled():
            raise ValueError("hour_cache is for inference only (use torch.no_grad())")

        context = sample["context"]
        context_union_idx = sample["context_union_idx"]
        target = sample["target"]

        num_union_hosts = sample["comp_union"].numel()

        if len(context) != len(context_union_idx):
            raise ValueError(
                "Context hours and union mappings must have equal lengths"
            )

        if len(context) == 0:
            raise ValueError("At least one historical context hour is required")

        aligned_hour_embeddings = []
        aligned_hour_masks = []

        for hour, union_idx in zip(context, context_union_idx):

            if hour_cache is not None and hour.hour in hour_cache:
                fused, present = hour_cache[hour.hour]
            else:
                if self.checkpoint_hours and self.training and torch.is_grad_enabled():
                    # Keep only each hour's result and recompute the hour in backward: storing the
                    # activations of 24 real hours needs more than 17 GB. node_x is passed as a tensor
                    # so that the helper finds the device whose dropout state it must replay.
                    fused, present = replay_checkpoint(
                        lambda _, h=hour: self.encode_hour(h),
                        hour.node_x,
                    )
                else:
                    fused, present = self.encode_hour(hour)
                if hour_cache is not None:
                    hour_cache[hour.hour] = (fused, present)

            # Move this hour's hosts to their positions in comp_union.
            # Hosts absent from this hour get a zero embedding.
            aligned, _ = align_host_embeddings(
                node_embeddings=fused,
                union_idx=union_idx,
                num_union_hosts=num_union_hosts,
            )

            aligned_present = torch.zeros(
                num_union_hosts,
                dtype=torch.bool,
                device=fused.device,
            )
            aligned_present[union_idx.to(fused.device)] = present

            aligned_hour_embeddings.append(aligned)
            aligned_hour_masks.append(aligned_present)

        # Chronological order is preserved by the dataset.
        # [time_steps, num_union_hosts, hidden_dim]
        temporal_input = torch.stack(aligned_hour_embeddings, dim=0)

        # [time_steps, num_union_hosts]
        temporal_masks = torch.stack(aligned_hour_masks, dim=0)

        # 6. Process historical representations through the temporal GRU.
        host_embeddings, ever_present = self.temporal(
            x=temporal_input,
            present=temporal_masks,
        )

        # 7. Score only the supplied target candidate edges.
        src_union = target["src_union"].to(host_embeddings.device)
        dst_union = target["dst_union"].to(host_embeddings.device)

        if src_union.dtype != torch.long or dst_union.dtype != torch.long:
            raise ValueError("Target edge indices must have dtype torch.long")

        if src_union.shape != dst_union.shape:
            raise ValueError("Source and destination edge counts differ")

        if src_union.numel() > 0:
            if (
                src_union.min() < 0
                or dst_union.min() < 0
                or src_union.max() >= num_union_hosts
                or dst_union.max() >= num_union_hosts
            ):
                raise ValueError("Target edge indices are outside comp_union")

        src_embeddings = host_embeddings[src_union]
        dst_embeddings = host_embeddings[dst_union]

        logits = self.edge_scorer(
            src_embeddings=src_embeddings,
            dst_embeddings=dst_embeddings,
            pair_features=target.get("pair_features"),
        )

        return {
            "logits": logits,
            "host_embeddings": host_embeddings,
            "host_present": ever_present,
        }
