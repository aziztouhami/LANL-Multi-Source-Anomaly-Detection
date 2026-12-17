
import torch

from src.data.dataset import TemporalEdgeDataset

dataset = TemporalEdgeDataset(
    "train",
    mode="train",
    max_target_positives=256,
)

sample = dataset[0]
comp_union = sample["comp_union"]

print("========== HOST ALIGNMENT ==========")

for i, hour in enumerate(sample["context"]):
    mapping = sample["context_union_idx"][i]

    # Check that each local host maps to its correct global ID.
    aligned_ids = comp_union[mapping]
    correct = torch.equal(aligned_ids, hour.host_comp_ids)

    print(
        f"Hour {i:02d}: "
        f"hosts={len(hour.host_comp_ids)}, "
        f"mapping_correct={correct}, "
        f"unique_mapping={mapping.unique().numel() == len(mapping)}, "
        f"valid_indices={mapping.min().item() >= 0 and mapping.max().item() < len(comp_union)}"
    )

print("\n========== SOURCE MASKS ==========")

for i, hour in enumerate(sample["context"]):
    print(f"\nHour {i:02d}")

    print("source_available:", hour.source_available.tolist())

    for source_idx, source_name in enumerate(
        ["auth", "proc", "flows", "dns"]
    ):
        count = hour.host_masks[:, source_idx].sum().item()
        print(
            f"{source_name}: "
            f"{count}/{len(hour.host_comp_ids)} hosts available"
        )

print("\n========== HOURLY DATA FIELDS ==========")

hour = sample["context"][-1]

for name, value in vars(hour).items():
    if torch.is_tensor(value):
        print(
            f"{name}: shape={tuple(value.shape)}, "
            f"dtype={value.dtype}"
        )
    else:
        print(f"{name}: type={type(value).__name__}")

print("\n========== TARGET ALIGNMENT ==========")

target = sample["target"]

src_check = torch.equal(
    comp_union[target["src_union"]],
    target["src_comp"],
)

dst_check = torch.equal(
    comp_union[target["dst_union"]],
    target["dst_comp"],
)

print("Source mapping correct:", src_check)
print("Destination mapping correct:", dst_check)
print("Target edges:", len(target["label"]))

print("\n========== COMPLETE ==========")
