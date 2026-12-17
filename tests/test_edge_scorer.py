
import pytest
import torch

from src.models.edge_scorer import EdgeScorer


def test_output_shape():
    model = EdgeScorer()
    src = torch.randn(10, 128)
    dst = torch.randn(10, 128)

    logits = model(src, dst)

    assert logits.shape == (10,)
    assert torch.isfinite(logits).all()


def test_backward_pass():
    model = EdgeScorer()
    src = torch.randn(8, 128, requires_grad=True)
    dst = torch.randn(8, 128, requires_grad=True)

    logits = model(src, dst)
    labels = torch.randint(0, 2, (8,)).float()

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, labels
    )
    loss.backward()

    assert src.grad is not None
    assert dst.grad is not None
    assert model.mlp[0].weight.grad is not None


def test_invalid_dimensions():
    model = EdgeScorer()

    with pytest.raises(ValueError):
        model(torch.randn(5, 64), torch.randn(5, 64))


def test_mismatched_shapes():
    model = EdgeScorer()

    with pytest.raises(ValueError):
        model(torch.randn(5, 128), torch.randn(4, 128))


def test_non_2d_inputs():
    model = EdgeScorer()

    with pytest.raises(ValueError):
        model(torch.randn(128), torch.randn(128))


def test_different_devices():
    model = EdgeScorer()

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    src = torch.randn(5, 128)
    dst = torch.randn(5, 128, device="cuda")

    with pytest.raises(ValueError):
        model(src, dst)


def test_empty_edges():
    model = EdgeScorer()

    logits = model(torch.empty(0, 128), torch.empty(0, 128))

    assert logits.shape == (0,)


def test_non_finite_embeddings():
    model = EdgeScorer()
    src = torch.randn(5, 128)
    dst = torch.randn(5, 128)
    src[0, 0] = float("nan")

    with pytest.raises(ValueError):
        model(src, dst)


def test_deterministic_evaluation():
    model = EdgeScorer()
    model.eval()

    src = torch.randn(5, 128)
    dst = torch.randn(5, 128)

    output1 = model(src, dst)
    output2 = model(src, dst)

    assert torch.allclose(output1, output2)
