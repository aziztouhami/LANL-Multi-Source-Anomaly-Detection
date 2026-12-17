
import pytest
import torch

from src.models.host_alignment import align_host_embeddings


def test_aligns_embeddings_to_union():
    embeddings = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0],
    ])
    union_idx = torch.tensor([0, 2])

    aligned, present = align_host_embeddings(
        embeddings, union_idx, 4
    )

    expected = torch.tensor([
        [1.0, 2.0],
        [0.0, 0.0],
        [3.0, 4.0],
        [0.0, 0.0],
    ])

    assert torch.equal(aligned, expected)
    assert torch.equal(
        present,
        torch.tensor([True, False, True, False]),
    )


def test_empty_hour():
    embeddings = torch.empty(0, 128)
    union_idx = torch.empty(0, dtype=torch.long)

    aligned, present = align_host_embeddings(
        embeddings, union_idx, 5
    )

    assert aligned.shape == (5, 128)
    assert not present.any()


def test_backward_pass():
    embeddings = torch.randn(2, 8, requires_grad=True)
    union_idx = torch.tensor([1, 3])

    aligned, _ = align_host_embeddings(embeddings, union_idx, 5)
    aligned.sum().backward()

    assert embeddings.grad is not None
    assert torch.all(embeddings.grad == 1)


def test_mismatched_counts():
    with pytest.raises(ValueError):
        align_host_embeddings(
            torch.randn(2, 8),
            torch.tensor([0]),
            4,
        )


def test_invalid_index():
    with pytest.raises(ValueError):
        align_host_embeddings(
            torch.randn(2, 8),
            torch.tensor([0, 5]),
            4,
        )


def test_duplicate_indices():
    with pytest.raises(ValueError):
        align_host_embeddings(
            torch.randn(2, 8),
            torch.tensor([1, 1]),
            4,
        )


def test_invalid_index_dtype():
    with pytest.raises(ValueError):
        align_host_embeddings(
            torch.randn(2, 8),
            torch.tensor([0.0, 1.0]),
            4,
        )


def test_non_finite_embeddings():
    embeddings = torch.randn(2, 8)
    embeddings[0, 0] = float("nan")

    with pytest.raises(ValueError):
        align_host_embeddings(
            embeddings,
            torch.tensor([0, 1]),
            4,
        )
