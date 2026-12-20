import pytest
import torch

from src.models.fusion import MultiSourceFusion


def test_output_shape():
    model = MultiSourceFusion(input_dim=8, hidden_dim=16)

    embeddings = torch.randn(5, 4, 8)
    masks = torch.ones(5, 4, dtype=torch.bool)

    output = model(embeddings, masks)

    assert output.shape == (5, 16)


def test_missing_sources_are_masked():
    model = MultiSourceFusion(input_dim=8, hidden_dim=16)
    model.eval()

    embeddings = torch.randn(2, 4, 8)
    masks = torch.tensor([
        [True, False, True, False],
        [False, True, False, True],
    ])

    changed = embeddings.clone()
    changed[~masks] = 100000.0

    output1 = model(embeddings, masks)
    output2 = model(changed, masks)

    assert torch.allclose(output1, output2)


def test_no_available_sources_produce_zero():
    model = MultiSourceFusion(input_dim=8, hidden_dim=16)

    embeddings = torch.randn(3, 4, 8)
    masks = torch.zeros(3, 4, dtype=torch.bool)

    output = model(embeddings, masks)

    assert torch.equal(output, torch.zeros_like(output))


def test_one_available_source():
    model = MultiSourceFusion(input_dim=8, hidden_dim=16)

    embeddings = torch.randn(2, 4, 8)
    masks = torch.tensor([
        [True, False, False, False],
        [False, False, True, False],
    ])

    output = model(embeddings, masks)

    assert output.shape == (2, 16)
    assert torch.isfinite(output).all()


def test_backward_pass():
    model = MultiSourceFusion(input_dim=8, hidden_dim=16)

    embeddings = torch.randn(3, 4, 8, requires_grad=True)
    masks = torch.ones(3, 4, dtype=torch.bool)

    output = model(embeddings, masks)
    output.sum().backward()

    assert embeddings.grad is not None
    assert torch.isfinite(embeddings.grad).all()


def test_invalid_source_count():
    model = MultiSourceFusion(input_dim=8, num_sources=4)

    embeddings = torch.randn(2, 3, 8)
    masks = torch.ones(2, 3, dtype=torch.bool)

    with pytest.raises(ValueError):
        model(embeddings, masks)


def test_invalid_mask_dtype():
    model = MultiSourceFusion(input_dim=8)

    embeddings = torch.randn(2, 4, 8)
    masks = torch.ones(2, 4)

    with pytest.raises(ValueError):
        model(embeddings, masks)


def test_non_finite_embeddings():
    model = MultiSourceFusion(input_dim=8)

    embeddings = torch.randn(2, 4, 8)
    embeddings[0, 0, 0] = float("nan")
    masks = torch.ones(2, 4, dtype=torch.bool)

    with pytest.raises(ValueError):
        model(embeddings, masks)


# --------------------------------------------------------------------------- fusion strategies (ablation knob)
@pytest.mark.parametrize("strategy", MultiSourceFusion.STRATEGIES)
def test_every_strategy_masks_missing_sources_and_backprops(strategy):
    torch.manual_seed(0)
    model = MultiSourceFusion(input_dim=8, hidden_dim=16, strategy=strategy)
    model.eval()
    embeddings = torch.randn(3, 4, 8, requires_grad=True)
    masks = torch.tensor([[True, False, True, False], [False, True, False, True], [False] * 4])

    changed = embeddings.detach().clone()
    changed[~masks] = 100000.0
    out = model(embeddings, masks)
    assert out.shape == (3, 16)
    assert torch.allclose(out, model(changed, masks), atol=1e-5)
    assert torch.equal(out[2], torch.zeros(16))             # host without any source

    out.sum().backward()
    assert torch.isfinite(embeddings.grad).all()


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError, match="strategy"):
        MultiSourceFusion(input_dim=8, strategy="sum")
