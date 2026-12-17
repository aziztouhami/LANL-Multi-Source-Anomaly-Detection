import torch
import torch.nn as nn

from src.models.auth_gnn import AuthGNN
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
    """

    def __init__(self, config: dict):
        super().__init__()

        self.auth_encoder = AuthGNN(**config["auth"])
        self.process_encoder = ProcessTransformer(**config["process"])
        self.flow_encoder = FlowCNN(**config["flows"])
        self.dns_encoder = DNSGRU(**config["dns"])

        self.fusion = MultiSourceFusion(**config["fusion"])
        self.temporal = TemporalGRU(**config["temporal"])
        self.edge_scorer = EdgeScorer(**config["edge_scorer"])

    def forward(self, sample: dict) -> dict:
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

            num_hosts = hour.node_x.shape[0]

            # 1. Authentication graph encoder.
            auth_embeddings = self.auth_encoder(
                node_x=hour.node_x,
                edge_index=hour.edge_index,
                edge_attr=hour.edge_attr,
            )

            # 2. Process sequence encoder.
            process_embeddings, process_present = self.process_encoder(
                proc_tokens=hour.proc_tokens,
                proc_start_end=hour.proc_start_end,
                proc_user_cat=hour.proc_user_cat,
                proc_pad_mask=hour.proc_pad_mask,
                proc_scalars=hour.proc_scalars,
                proc_host_idx=hour.proc_host_idx,
                num_hosts=num_hosts,
            )

            # 3. Network flow encoder.
            flow_embeddings, flow_present = self.flow_encoder(
                flow_x=hour.flow_x,
                flow_scalars=hour.flow_scalars,
                flow_host_idx=hour.flow_host_idx,
                num_hosts=num_hosts,
            )

            # 4. DNS sequence encoder.
            dns_embeddings, dns_present = self.dns_encoder(
                dns_tokens=hour.dns_tokens,
                dns_pad_mask=hour.dns_pad_mask,
                dns_scalars=hour.dns_scalars,
                dns_host_idx=hour.dns_host_idx,
                num_hosts=num_hosts,
            )

            # Dataset masks are authoritative for source availability.
            expected_masks = hour.host_masks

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

            source_embeddings = [
                auth_embeddings,
                process_embeddings,
                flow_embeddings,
                dns_embeddings,
            ]

            # Align every source's local host indices into comp_union.
            aligned_sources = []

            for embedding in source_embeddings:
                aligned, _ = align_host_embeddings(
                    node_embeddings=embedding,
                    union_idx=union_idx,
                    num_union_hosts=num_union_hosts,
                )
                aligned_sources.append(aligned)

            # [num_union_hosts, 4, 128]
            source_tensor = torch.stack(aligned_sources, dim=1)

            # [num_union_hosts, 4]
            source_masks, _ = align_host_embeddings(
                node_embeddings=expected_masks.float(),
                union_idx=union_idx,
                num_union_hosts=num_union_hosts,
            )

            source_masks = source_masks.bool()

            # 5. Fuse the four sources for each host.
            fused = self.fusion(
                source_embeddings=source_tensor,
                source_masks=source_masks,
            )

            aligned_hour_embeddings.append(fused)
            aligned_hour_masks.append(source_masks.any(dim=1))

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
        src_union = target["src_union"]
        dst_union = target["dst_union"]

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
        )

        return {
            "logits": logits,
            "host_embeddings": host_embeddings,
            "host_present": ever_present,
        }
