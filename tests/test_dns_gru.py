import pytest
import torch

from src.models.dns_gru import DNSGRU


@pytest.fixture
def model():
    torch.manual_seed(42)
    result = DNSGRU(
        vocab_size=20,
        scalar_dim=3,
        max_length=6,
        hidden_dim=16,
        dropout=0.0,
    )
    result.eval()
    return result


@pytest.fixture
def inputs():
    torch.manual_seed(10)

    return {
        "dns_tokens": torch.tensor([
            [2, 4, 5, 0, 0, 0],
            [2, 6, 7, 8, 0, 0],
            [2, 9, 0, 0, 0, 0],
        ], dtype=torch.int32),
        "dns_pad_mask": torch.tensor([
            [False, False, False, True, True, True],
            [False, False, False, False, True, True],
            [False, False, True, True, True, True],
        ]),
        "dns_scalars": torch.randn(3, 3),
        "dns_host_idx": torch.tensor([0, 0, 2]),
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


def test_multiple_sequences_are_mean_aggregated(model, inputs):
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


def test_padding_does_not_affect_output(model, inputs):
    original, _ = run_model(model, inputs, num_hosts=3)

    changed = {key: value.clone() for key, value in inputs.items()}

    changed["dns_tokens"][0, 3:] = torch.tensor([10, 11, 12])

    modified, _ = run_model(model, changed, num_hosts=3)

    torch.testing.assert_close(original, modified)


def test_empty_dns_input(model):
    inputs = {
        "dns_tokens": torch.empty((0, 6), dtype=torch.int32),
        "dns_pad_mask": torch.empty((0, 6), dtype=torch.bool),
        "dns_scalars": torch.empty((0, 3)),
        "dns_host_idx": torch.empty((0,), dtype=torch.long),
    }

    embeddings, present = run_model(model, inputs, num_hosts=3)

    assert embeddings.shape == (3, 16)
    assert not present.any()
    assert torch.count_nonzero(embeddings) == 0


def test_backward_pass(model, inputs):
    model.train()

    embeddings, _ = run_model(model, inputs)
    embeddings.square().mean().backward()

    assert model.token_embedding.weight.grad is not None
    assert model.gru.weight_ih_l0.grad is not None
    assert model.scalar_projection[0].weight.grad is not None


def test_invalid_host_index_raises_error(model, inputs):
    inputs["dns_host_idx"][0] = 10

    with pytest.raises(ValueError, match="invalid host indices"):
        run_model(model, inputs)


def test_invalid_token_id_raises_error(model, inputs):
    inputs["dns_tokens"][0, 1] = 25

    with pytest.raises(ValueError, match="invalid token IDs"):
        run_model(model, inputs)


def test_invalid_padding_mask_raises_error(model, inputs):
    inputs["dns_pad_mask"][0, 0] = True

    with pytest.raises(ValueError, match="CLS position"):
        run_model(model, inputs)


def test_deterministic_in_eval_mode(model, inputs):
    first, _ = run_model(model, inputs)
    second, _ = run_model(model, inputs)

    torch.testing.assert_close(first, second)
