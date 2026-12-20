"""Tests for the complete MultiSourceModel on tiny synthetic samples (no data/ needed)."""
import pytest
import torch

from src.models.multi_source_model import MultiSourceModel
from tests.conftest import requires_data
from tests.synthetic import SMALL_CONFIG, fake_sample


@pytest.fixture
def model():
    torch.manual_seed(0)
    return MultiSourceModel(SMALL_CONFIG)


def test_forward_shapes(model):
    sample = fake_sample(t=5)
    out = model(sample)
    n_union = sample["comp_union"].numel()
    assert out["logits"].shape == (sample["target"]["n_edges"],)
    assert out["host_embeddings"].shape == (n_union, SMALL_CONFIG["temporal"]["hidden_dim"])
    assert out["host_present"].shape == (n_union,)
    assert torch.isfinite(out["logits"]).all()


def test_every_component_receives_gradient(model):
    sample = fake_sample(t=5)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(sample)["logits"], sample["target"]["label"])
    loss.backward()
    for name in ("auth_encoder", "process_encoder", "flow_encoder", "dns_encoder", "fusion", "temporal", "edge_scorer"):
        grads = [p.grad for p in getattr(model, name).parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads), f"{name} gets no gradient"


def test_hour_cache_gives_identical_scores(model):
    """Inference cache: consecutive hours reuse encodings and must not change any score."""
    model.eval()
    a, b = fake_sample(t=5), fake_sample(t=6)          # share context hours 3 and 4
    with torch.no_grad():
        plain_a, plain_b = model(a)["logits"], model(b)["logits"]
        cache = {}
        cached_a = model(a, hour_cache=cache)["logits"]
        assert set(cache) == {2, 3, 4}
        cached_b = model(b, hour_cache=cache)["logits"]  # hours 3, 4 come from the cache
    assert torch.allclose(plain_a, cached_a, atol=1e-6)
    assert torch.allclose(plain_b, cached_b, atol=1e-6)


def test_hour_cache_refused_during_training(model):
    with pytest.raises(ValueError, match="inference only"):
        model(fake_sample(t=5), hour_cache={})


def test_host_only_in_target_has_no_history(model):
    """A computer never seen in the context hours gets the zero (initial) state and host_present = False."""
    sample = fake_sample(t=5, extra_target_comps=[999])
    out = model(sample)
    i = int(torch.searchsorted(sample["comp_union"], torch.tensor(999)))
    assert sample["comp_union"][i] == 999
    assert not out["host_present"][i]
    assert torch.equal(out["host_embeddings"][i], torch.zeros(SMALL_CONFIG["temporal"]["hidden_dim"]))


def test_source_mask_mismatch_is_detected(model):
    sample = fake_sample(t=5)
    hour = sample["context"][0]
    hour.host_masks = hour.host_masks.clone()
    hour.host_masks[:, 1] = ~hour.host_masks[:, 1]   # claim proc presence that the proc records contradict
    with pytest.raises(RuntimeError, match="Source presence mismatch"):
        model(sample)


def test_scores_depend_only_on_context(model):
    """Same context + same candidate edges -> same scores, whatever the (unused) target labels are."""
    model.eval()
    sample = fake_sample(t=5)
    with torch.no_grad():
        before = model(sample)["logits"]
        sample["target"]["label"] = 1 - sample["target"]["label"]
        after = model(sample)["logits"]
    assert torch.equal(before, after)


# --------------------------------------------------------------------------- real data (skips without data/)
@requires_data
def test_real_sample_through_real_model():
    """Integration: one real TemporalEdgeDataset sample (2 context hours, few targets) fits the real configs/model.yaml."""
    from src.data.dataset import TemporalEdgeDataset
    from src.train.common import build_model

    torch.manual_seed(0)
    model = build_model().eval()
    ds = TemporalEdgeDataset("train", mode="train", window=2, max_target_positives=64)
    sample = ds[0]
    with torch.no_grad():
        out = model(sample)
    assert out["logits"].shape == sample["target"]["label"].shape
    assert torch.isfinite(out["logits"]).all()


# --------------------------------------------------------------------------- ablation knobs
@pytest.mark.parametrize("sources", [["auth"], ["proc"], ["flows"], ["dns"], ["auth", "proc", "flows"]])
def test_source_subset_trains_and_skips_disabled_encoders(sources):
    torch.manual_seed(0)
    model = MultiSourceModel({**SMALL_CONFIG, "sources": sources})
    names = {"auth": "auth_encoder", "proc": "process_encoder", "flows": "flow_encoder", "dns": "dns_encoder"}
    for src, attr in names.items():
        assert (getattr(model, attr) is not None) == (src in sources)
    sample = fake_sample(t=5)
    out = model(sample)
    assert torch.isfinite(out["logits"]).all()
    torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], sample["target"]["label"]).backward()


def test_disabled_source_inputs_are_ignored():
    """With DNS disabled, changing the DNS inputs of every context hour must not change any score."""
    torch.manual_seed(0)
    model = MultiSourceModel({**SMALL_CONFIG, "sources": ["auth", "proc", "flows"]}).eval()
    a, b = fake_sample(t=5), fake_sample(t=5)
    for h in b["context"]:
        h.dns_scalars = h.dns_scalars + 100.0
    with torch.no_grad():
        assert torch.equal(model(a)["logits"], model(b)["logits"])


def test_unknown_source_rejected():
    with pytest.raises(ValueError, match="sources"):
        MultiSourceModel({**SMALL_CONFIG, "sources": ["auth", "email"]})


@pytest.mark.parametrize("strategy", ["concat", "mean", "attention"])
def test_fusion_strategies_in_full_model(strategy):
    torch.manual_seed(0)
    cfg = {**SMALL_CONFIG, "fusion": {**SMALL_CONFIG["fusion"], "strategy": strategy}}
    out = MultiSourceModel(cfg)(fake_sample(t=5))
    assert torch.isfinite(out["logits"]).all()


# --------------------------------------------------------------------------- activation checkpointing
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_checkpointing_does_not_change_gradients(device, monkeypatch):
    """Recomputing hours in backward must replay the same dropout, otherwise gradients are silently wrong."""
    from src.models import process_transformer
    from src.train.common import sample_to_device
    cfg = {k: ({**v, "dropout": 0.5} if isinstance(v, dict) else v) for k, v in SMALL_CONFIG.items()}
    sample = sample_to_device(fake_sample(t=5), torch.device(device))

    def grads(checkpointed):
        torch.manual_seed(0)
        model = MultiSourceModel(cfg).to(device).train()
        model.checkpoint_hours = checkpointed
        with monkeypatch.context() as m:
            if not checkpointed:
                m.setattr(process_transformer, "replay_checkpoint", lambda fn, *a: fn(*a))
            torch.manual_seed(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(sample)["logits"], sample["target"]["label"])
            loss.backward()
        return loss.item(), {n: p.grad.cpu() for n, p in model.named_parameters() if p.grad is not None}

    (loss_a, a), (loss_b, b) = grads(False), grads(True)
    assert loss_a == pytest.approx(loss_b, abs=1e-5)
    assert a.keys() == b.keys()
    for name in a:
        assert torch.allclose(a[name], b[name], atol=1e-5), name
