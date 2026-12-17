import pytest
import torch

from src.models.temporal_gru import TemporalGRU


def test_output_shapes():
    model = TemporalGRU(input_dim=8, hidden_dim=16)

    x = torch.randn(5, 4, 8)
    present = torch.ones(5, 4, dtype=torch.bool)

    embeddings, ever_present = model(x, present)

    assert embeddings.shape == (4, 16)
    assert ever_present.shape == (4,)
    assert ever_present.all()


def test_missing_hosts_preserve_state():
    model = TemporalGRU(input_dim=8, hidden_dim=16, dropout=0.0)
    model.eval()

    x = torch.randn(3, 2, 8)
    present = torch.tensor([
        [True, False],
        [False, False],
        [False, True],
    ])

    embeddings, ever_present = model(x, present)

    assert embeddings.shape == (2, 16)
    assert ever_present.tolist() == [True, True]
    assert torch.isfinite(embeddings).all()


def test_never_present_host_keeps_zero_state():
    model = TemporalGRU(input_dim=8, hidden_dim=16, dropout=0.0)

    x = torch.randn(4, 3, 8)
    present = torch.tensor([
        [True, False, False],
        [True, False, False],
        [False, False, False],
        [True, False, False],
    ])

    embeddings, ever_present = model(x, present)

    assert ever_present.tolist() == [True, False, False]
    assert torch.equal(embeddings[1], torch.zeros(16))
    assert torch.equal(embeddings[2], torch.zeros(16))


def test_backward_pass():
    model = TemporalGRU(input_dim=8, hidden_dim=16)

    x = torch.randn(4, 3, 8, requires_grad=True)
    present = torch.ones(4, 3, dtype=torch.bool)

    embeddings, _ = model(x, present)
    embeddings.sum().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_multiple_layers():
    model = TemporalGRU(
        input_dim=8,
        hidden_dim=16,
        num_layers=2,
    )

    x = torch.randn(4, 3, 8)
    present = torch.ones(4, 3, dtype=torch.bool)

    embeddings, _ = model(x, present)

    assert embeddings.shape == (3, 16)


def test_invalid_input_dimension():
    model = TemporalGRU(input_dim=8, hidden_dim=16)

    x = torch.randn(4, 3, 10)
    present = torch.ones(4, 3, dtype=torch.bool)

    with pytest.raises(ValueError):
        model(x, present)


def test_invalid_presence_dtype():
    model = TemporalGRU(input_dim=8, hidden_dim=16)

    x = torch.randn(4, 3, 8)
    present = torch.ones(4, 3)

    with pytest.raises(ValueError):
        model(x, present)


def test_non_finite_input():
    model = TemporalGRU(input_dim=8, hidden_dim=16)

    x = torch.randn(4, 3, 8)
    x[0, 0, 0] = float("nan")
    present = torch.ones(4, 3, dtype=torch.bool)

    with pytest.raises(ValueError):
        model(x, present)
