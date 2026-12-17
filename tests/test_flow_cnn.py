import pytest
import torch

from src.models.flow_cnn import FlowCNN


@pytest.fixture
def model():
    torch.manual_seed(42)
    result = FlowCNN(
        input_dim=5,
        scalar_dim=3,
        num_bins=8,
        conv_channels=8,
        hidden_dim=16,
        dropout=0.0,
    )
    result.eval()
    return result


@pytest.fixture
def inputs():
    torch.manual_seed(10)

    return {
        "flow_x": torch.randn(3, 8, 5),
        "flow_scalars": torch.randn(3, 3),
        "flow_host_idx": torch.tensor([0, 0, 2]),
    }


def run_model(model, inputs, num_hosts=4):
    return model(**inputs, num_hosts=num_hosts)


def test_output_shapes(model, inputs):
    embeddings, present = run_model(model, inputs)

    assert embeddings.shape == (4, 16)
    assert present.shape == (4,)
    assert present.dtype == torch.bool


def test_host_presence_and_missing_embeddings(model, inputs):
    embeddings, present = run_model(model, inputs)

    assert present.tolist() == [True, False, True, False]
    assert torch.count_nonzero(embeddings[1]) == 0
    assert torch.count_nonzero(embeddings[3]) == 0


def test_multiple_records_are_mean_aggregated(model, inputs):
    combined, _ = run_model(model, inputs)

    individual = []

    for i in range(2):
        one = {
            key: value[i:i + 1]
            for key, value in inputs.items()
        }
        embedding, _ = run_model(model, one, num_hosts=1)
        individual.append(embedding[0])

    expected = torch.stack(individual).mean(dim=0)

    torch.testing.assert_close(combined[0], expected)


def test_empty_flow_input(model):
    inputs = {
        "flow_x": torch.empty((0, 8, 5)),
        "flow_scalars": torch.empty((0, 3)),
        "flow_host_idx": torch.empty((0,), dtype=torch.long),
    }

    embeddings, present = run_model(model, inputs, num_hosts=3)

    assert embeddings.shape == (3, 16)
    assert not present.any()
    assert torch.count_nonzero(embeddings) == 0


def test_backward_pass(model, inputs):
    model.train()

    embeddings, _ = run_model(model, inputs)
    embeddings.square().mean().backward()

    assert model.cnn[0].weight.grad is not None
    assert model.cnn[3].weight.grad is not None
    assert model.scalar_projection[0].weight.grad is not None


def test_invalid_host_index_raises_error(model, inputs):
    inputs["flow_host_idx"][0] = 10

    with pytest.raises(ValueError, match="invalid host indices"):
        run_model(model, inputs)


def test_invalid_feature_dimension_raises_error(model, inputs):
    inputs["flow_x"] = torch.randn(3, 8, 6)

    with pytest.raises(ValueError, match="input dimension"):
        run_model(model, inputs)


def test_invalid_number_of_bins_raises_error(model, inputs):
    inputs["flow_x"] = torch.randn(3, 7, 5)

    with pytest.raises(ValueError, match="minute bins"):
        run_model(model, inputs)


def test_non_finite_features_raise_error(model, inputs):
    inputs["flow_x"][0, 0, 0] = float("nan")

    with pytest.raises(ValueError, match="non-finite"):
        run_model(model, inputs)


def test_deterministic_in_eval_mode(model, inputs):
    first, _ = run_model(model, inputs)
    second, _ = run_model(model, inputs)

    torch.testing.assert_close(first, second)
