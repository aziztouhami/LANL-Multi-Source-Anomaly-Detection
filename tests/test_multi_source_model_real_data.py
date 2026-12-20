"""Integration test for MultiSourceModel: one real sample, forward + backward.

Skips cleanly when the prepared data/ folder is absent (see tests/conftest.py).
"""
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import TemporalEdgeDataset  # noqa: E402
from src.models.multi_source_model import MultiSourceModel  # noqa: E402
from tests.conftest import requires_data  # noqa: E402

pytestmark = requires_data


def build_model() -> MultiSourceModel:
    torch.manual_seed(0)
    cfg = yaml.safe_load((ROOT / "configs" / "model.yaml").read_text())["model"]
    return MultiSourceModel(cfg)


def load_sample():
    dataset = TemporalEdgeDataset(
        "train", mode="train", window=2, max_target_positives=64
    )
    return dataset[0]


def test_forward_output_shapes_and_finite():
    model = build_model().eval()
    sample = load_sample()

    with torch.no_grad():
        out = model(sample)

    n_edges = len(sample["target"]["label"])
    n_union = sample["comp_union"].numel()

    assert out["logits"].shape == (n_edges,)
    assert torch.isfinite(out["logits"]).all()
    assert out["host_embeddings"].shape == (n_union, 128)
    assert out["host_present"].shape == (n_union,)


def test_backward_gives_gradients():
    model = build_model().train()
    sample = load_sample()

    out = model(sample)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        out["logits"], sample["target"]["label"].float()
    )
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert all(torch.isfinite(g).all() for g in grads)


def test_logits_ignore_target_labels():
    """The model must not use labels: changing them leaves the logits unchanged."""
    model = build_model().eval()
    sample = load_sample()

    with torch.no_grad():
        before = model(sample)["logits"].clone()
        sample["target"]["label"] = 1.0 - sample["target"]["label"]
        after = model(sample)["logits"]

    assert torch.equal(before, after)
