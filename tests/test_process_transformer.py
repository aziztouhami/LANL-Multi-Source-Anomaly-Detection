import pytest
import torch

from src.models.process_transformer import ProcessTransformer


@pytest.fixture
def model():
    torch.manual_seed(42)
    result = ProcessTransformer(
        vocab_size=20,
        start_end_size=3,
        user_cat_size=8,
        scalar_dim=5,
        max_length=6,
        hidden_dim=16,
        num_heads=4,
        num_layers=2,
        feedforward_dim=32,
        dropout=0.0,
    )
    result.eval()
    return result


@pytest.fixture
def inputs():
    torch.manual_seed(10)

    return {
        "proc_tokens": torch.tensor([
            [2, 4, 5, 0, 0, 0],
            [2, 6, 7, 8, 0, 0],
            [2, 9, 0, 0, 0, 0],
        ], dtype=torch.int32),
        "proc_start_end": torch.tensor([
            [0, 1, 2, 0, 0, 0],
            [0, 1, 2, 1, 0, 0],
            [0, 2, 0, 0, 0, 0],
        ], dtype=torch.int32),
        "proc_user_cat": torch.tensor([
            [0, 5, 6, 0, 0, 0],
            [0, 5, 5, 6, 0, 0],
            [0, 6, 0, 0, 0, 0],
        ], dtype=torch.int32),
        "proc_pad_mask": torch.tensor([
            [False, False, False, True, True, True],
            [False, False, False, False, True, True],
            [False, False, True, True, True, True],
        ]),
        "proc_scalars": torch.randn(3, 5),
        "proc_host_idx": torch.tensor([0, 0, 2]),
    }


def run_model(model, inputs, num_hosts=4):
    return model(**inputs, num_hosts=num_hosts)


def test_output_shapes(model, inputs):
    embeddings, present = run_model(model, inputs)

    assert embeddings.shape == (4, 16)
    assert present.shape == (4,)
    assert present.dtype == torch.bool


def test_host_presence_mask(model, inputs):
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


def test_padding_does_not_affect_cls_representation(model, inputs):
    original, _ = run_model(model, inputs, num_hosts=3)

    changed = {key: value.clone() for key, value in inputs.items()}

    # Change only positions marked as padding.
    changed["proc_tokens"][0, 3:] = torch.tensor([10, 11, 12])
    changed["proc_start_end"][0, 3:] = torch.tensor([1, 2, 1])
    changed["proc_user_cat"][0, 3:] = torch.tensor([5, 6, 7])

    modified, _ = run_model(model, changed, num_hosts=3)

    torch.testing.assert_close(original, modified)


def test_empty_process_input(model):
    inputs = {
        "proc_tokens": torch.empty((0, 6), dtype=torch.int32),
        "proc_start_end": torch.empty((0, 6), dtype=torch.int32),
        "proc_user_cat": torch.empty((0, 6), dtype=torch.int32),
        "proc_pad_mask": torch.empty((0, 6), dtype=torch.bool),
        "proc_scalars": torch.empty((0, 5)),
        "proc_host_idx": torch.empty((0,), dtype=torch.long),
    }

    embeddings, present = run_model(model, inputs, num_hosts=3)

    assert embeddings.shape == (3, 16)
    assert not present.any()
    assert torch.count_nonzero(embeddings) == 0


def test_backward_pass(model, inputs):
    model.train()

    embeddings, _ = run_model(model, inputs)
    loss = embeddings.square().mean()
    loss.backward()

    assert model.token_embedding.weight.grad is not None
    assert model.scalar_projection[0].weight.grad is not None


def test_invalid_host_index_raises_error(model, inputs):
    inputs["proc_host_idx"][0] = 10

    with pytest.raises(ValueError, match="invalid host indices"):
        run_model(model, inputs)


def test_invalid_token_id_raises_error(model, inputs):
    inputs["proc_tokens"][0, 1] = 25

    with pytest.raises(ValueError, match="invalid token IDs"):
        run_model(model, inputs)


def test_invalid_padding_mask_raises_error(model, inputs):
    inputs["proc_pad_mask"][0, 0] = True

    with pytest.raises(ValueError, match="CLS position"):
        run_model(model, inputs)


def test_deterministic_in_eval_mode(model, inputs):
    first, _ = run_model(model, inputs)
    second, _ = run_model(model, inputs)

    torch.testing.assert_close(first, second)


def test_length_grouping_matches_one_sequence_at_a_time():
    """Sorting by length and trimming padding must not change any host embedding."""
    torch.manual_seed(0)
    model = ProcessTransformer(vocab_size=20, max_length=12, hidden_dim=8, num_heads=2, num_layers=1,
                               feedforward_dim=16, dropout=0.0, chunk_size=3).eval()
    lengths = torch.tensor([12, 1, 5, 3, 9, 2, 7])
    n = len(lengths)
    pad = torch.arange(12).unsqueeze(0) >= lengths.unsqueeze(1)
    tokens = torch.randint(3, 20, (n, 12)).masked_fill(pad, 0)
    start_end = torch.randint(0, model.start_end_size, (n, 12))
    user_cat = torch.randint(0, model.user_cat_size, (n, 12))
    scalars = torch.randn(n, 5)
    host_idx = torch.tensor([0, 0, 1, 2, 2, 2, 4])
    with torch.no_grad():
        out, present = model(tokens, start_end, user_cat, pad, scalars, host_idx, 5)
        expected = torch.zeros(5, 8)
        for i in range(n):
            one, _ = model(tokens[i:i + 1], start_end[i:i + 1], user_cat[i:i + 1], pad[i:i + 1], scalars[i:i + 1],
                           torch.zeros(1, dtype=torch.long), 1)
            expected[host_idx[i]] += one[0]
        expected /= torch.bincount(host_idx, minlength=5).clamp(min=1).unsqueeze(1)
    assert torch.allclose(out, expected, atol=1e-5)
    assert present.tolist() == [True, True, True, False, True]
