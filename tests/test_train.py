"""Tests for src/train: config consistency, validation metrics, device moves, a training step, checkpoints, cache pruning."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.prep_utils import LeakageError
from src.models.multi_source_model import MultiSourceModel
from src.train.common import (build_model, load_checkpoint, load_model_config, load_train_config, prune_hour_cache,
                              sample_to_device, save_checkpoint)
from src.train.link_metrics import average_precision, roc_auc
from tests.synthetic import SMALL_CONFIG, fake_sample

ROOT = Path(__file__).resolve().parents[1]


def _yaml(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- configs
def test_model_config_matches_the_data_contract():
    """Every input size in configs/model.yaml must equal what the Dataset delivers (features.yaml minus the
    constant features dropped by dataset.yaml; enum sizes from the ID mappings)."""
    m = load_model_config()
    feat = _yaml("features.yaml")
    dropped = _yaml("dataset.yaml")["decisions"]["drop_constant_features"]["features"]
    enums = json.loads((ROOT / "reports" / "prep" / "mapping_stats.json").read_text(encoding="utf-8"))["enum_sizes"]

    assert m["auth"]["node_dim"] == feat["auth_graph"]["node_features"]["dim"] - len(dropped["node_x"])
    assert m["auth"]["edge_dim"] == feat["auth_graph"]["edge_features"]["dim"] - len(dropped["edge_attr"])
    assert m["process"]["vocab_size"] == feat["vocab"]["proc_vocab_size_with_specials"]
    assert m["process"]["max_length"] == feat["proc"]["sequence"]["positions"]
    assert m["process"]["scalar_dim"] == feat["proc"]["scalars"]["dim"] - len(dropped["proc_scalars"])
    assert m["process"]["start_end_size"] == enums["start_end"]
    assert m["process"]["user_cat_size"] == enums["user_category"]
    assert m["dns"]["vocab_size"] == feat["vocab"]["dns_vocab_size_with_specials"]
    assert m["dns"]["max_length"] == feat["dns"]["sequence"]["positions"]
    assert m["dns"]["scalar_dim"] == feat["dns"]["scalars"]["dim"] - len(dropped["dns_scalars"])
    assert m["flows"]["input_dim"] == feat["flows"]["bin_features"]["dim"] - len(dropped["flow_minute_x"])
    assert m["flows"]["num_bins"] == feat["flows"]["bins"]
    assert m["flows"]["scalar_dim"] == feat["flows"]["scalars"]["dim"] - len(dropped["flow_scalars"])
    # the encoders all feed the fusion, which feeds the temporal GRU, which feeds the edge scorer
    for enc in ("auth", "process", "dns", "flows"):
        assert m[enc]["hidden_dim"] == m["fusion"]["input_dim"]
    assert m["fusion"]["hidden_dim"] == m["temporal"]["input_dim"]
    assert m["temporal"]["hidden_dim"] == m["edge_scorer"]["embedding_dim"]


def test_real_config_builds_the_model():
    model = build_model()
    assert isinstance(model, MultiSourceModel)
    assert sum(p.numel() for p in model.parameters()) > 0


def test_train_config_has_required_keys():
    cfg = load_train_config()
    for key in ("method_name", "seed", "device", "epochs", "learning_rate", "weight_decay", "grad_clip_norm", "shuffle",
                "num_workers", "max_target_positives", "early_stopping_patience", "log_every"):
        assert key in cfg, key


# --------------------------------------------------------------------------- metrics
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_link_metrics_match_sklearn_with_ties(seed):
    rng = np.random.default_rng(seed)
    y = rng.random(500) < 0.2
    s = rng.integers(0, 20, size=500).astype(float)          # many ties on purpose
    assert average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_link_metrics_degenerate_inputs():
    assert np.isnan(average_precision(np.zeros(5, bool), np.arange(5.0)))
    assert np.isnan(roc_auc(np.ones(5, bool), np.arange(5.0)))
    assert roc_auc(np.array([0, 1]), np.array([0.0, 1.0])) == 1.0


# --------------------------------------------------------------------------- training mechanics
def test_sample_to_device_keeps_structure():
    sample = fake_sample(t=4)
    moved = sample_to_device(sample, torch.device("cpu"))
    assert moved["t"] == sample["t"]
    assert len(moved["context"]) == len(sample["context"])
    assert torch.equal(moved["target"]["label"], sample["target"]["label"])
    assert moved["target"]["n_edges"] == sample["target"]["n_edges"]


def test_training_steps_reduce_the_loss():
    """The full model can fit a fixed tiny sample: the loss goes down (checks gradients flow end to end)."""
    torch.manual_seed(0)
    model = MultiSourceModel(SMALL_CONFIG)
    sample = fake_sample(t=5)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(30):
        loss = loss_fn(model(sample)["logits"], sample["target"]["label"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    # Predicting only the class ratio (1/3 positives) gives loss H(1/3) = 0.637; going clearly below it means the
    # model learned something from the context hours, i.e. gradients reach the whole network.
    p = sample["target"]["label"].mean().item()
    base_rate_loss = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    assert losses[-1] < losses[0]
    assert losses[-1] < base_rate_loss - 0.03


def test_prune_hour_cache():
    cache = {h: None for h in range(10)}
    prune_hour_cache(cache, 6)
    assert sorted(cache) == [6, 7, 8, 9]


def test_checkpoint_roundtrip_and_split_guard(tmp_path):
    torch.manual_seed(0)
    model = MultiSourceModel(SMALL_CONFIG)
    opt = torch.optim.AdamW(model.parameters())
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, opt, epoch=3, best_metric=0.5, history=[{"epoch": 3}], model_cfg=SMALL_CONFIG,
                    train_cfg={"seed": 1})
    ckpt = load_checkpoint(path, torch.device("cpu"))
    restored = MultiSourceModel(ckpt["model_config"])
    restored.load_state_dict(ckpt["model_state"])
    assert ckpt["epoch"] == 3 and ckpt["best_metric"] == 0.5
    sample = fake_sample(t=5)
    model.eval(), restored.eval()
    with torch.no_grad():
        assert torch.equal(model(sample)["logits"], restored(sample)["logits"])

    ckpt["split_hash"] = "0" * 64                              # pretend it was trained under another split
    torch.save(ckpt, path)
    with pytest.raises(LeakageError):
        load_checkpoint(path, torch.device("cpu"))


# --------------------------------------------------------------------------- experiment overrides
def test_apply_overrides():
    from src.train.common import apply_overrides
    cfg, model_cfg = load_train_config(), load_model_config()
    apply_overrides(cfg, model_cfg, ["learning_rate=0.0005", "model.fusion.strategy=attention",
                                     "model.sources=[auth, dns]", "model.temporal.hidden_dim=64"])
    assert cfg["learning_rate"] == 0.0005
    assert model_cfg["fusion"]["strategy"] == "attention"
    assert model_cfg["sources"] == ["auth", "dns"]
    assert model_cfg["temporal"]["hidden_dim"] == 64
    for bad in ("learnig_rate=1", "model.fusion.hiden_dim=3", "model.nope.x=1", "no_equals_sign"):
        with pytest.raises((KeyError, ValueError)):
            apply_overrides(cfg, model_cfg, [bad])
