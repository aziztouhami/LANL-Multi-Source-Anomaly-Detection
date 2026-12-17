
import pytest
import torch

from src.models.auth_gnn import AuthGNN


@pytest.fixture
def graph():
    """Create a small authentication graph for testing."""
    torch.manual_seed(42)

    node_x = torch.randn(5, 26)

    edge_index = torch.tensor(
        [
            [0, 1, 2, 3, 4, 0],
            [1, 2, 3, 4, 0, 2],
        ],
        dtype=torch.long,
    )

    edge_attr = torch.randn(6, 28)

    return node_x, edge_index, edge_attr


def test_output_shape(graph):
    node_x, edge_index, edge_attr = graph
    model = AuthGNN(hidden_dim=64)

    output = model(node_x, edge_index, edge_attr)

    assert output.shape == (5, 64)
    assert torch.isfinite(output).all()


def test_backward_pass(graph):
    node_x, edge_index, edge_attr = graph
    model = AuthGNN(hidden_dim=64)

    output = model(node_x, edge_index, edge_attr)
    loss = output.square().mean()
    loss.backward()

    assert model.node_encoder[0].weight.grad is not None


def test_invalid_node_dimension(graph):
    _, edge_index, edge_attr = graph
    model = AuthGNN()

    invalid_node_x = torch.randn(5, 25)

    with pytest.raises(ValueError, match="node_x"):
        model(invalid_node_x, edge_index, edge_attr)


def test_invalid_edge_index_shape(graph):
    node_x, _, edge_attr = graph
    model = AuthGNN()

    invalid_edge_index = torch.tensor([0, 1, 2])

    with pytest.raises(ValueError, match="edge_index"):
        model(node_x, invalid_edge_index, edge_attr)


def test_edge_attribute_count_mismatch(graph):
    node_x, edge_index, _ = graph
    model = AuthGNN()

    invalid_edge_attr = torch.randn(5, 28)

    with pytest.raises(ValueError, match="edge counts differ"):
        model(node_x, edge_index, invalid_edge_attr)


def test_invalid_edge_index_dtype(graph):
    node_x, edge_index, edge_attr = graph
    model = AuthGNN()

    invalid_edge_index = edge_index.int()

    with pytest.raises(ValueError, match="torch.long"):
        model(node_x, invalid_edge_index, edge_attr)


def test_out_of_range_edge_index(graph):
    node_x, _, edge_attr = graph
    model = AuthGNN()

    invalid_edge_index = torch.tensor(
        [[0, 1], [1, 5]],
        dtype=torch.long,
    )

    invalid_edge_attr = torch.randn(2, 28)

    with pytest.raises(ValueError, match="invalid node indices"):
        model(node_x, invalid_edge_index, invalid_edge_attr)


def test_non_finite_node_features(graph):
    node_x, edge_index, edge_attr = graph
    model = AuthGNN()

    node_x = node_x.clone()
    node_x[0, 0] = float("nan")

    with pytest.raises(ValueError, match="node_x"):
        model(node_x, edge_index, edge_attr)


def test_non_finite_edge_features(graph):
    node_x, edge_index, edge_attr = graph
    model = AuthGNN()

    edge_attr = edge_attr.clone()
    edge_attr[0, 0] = float("inf")

    with pytest.raises(ValueError, match="edge_attr"):
        model(node_x, edge_index, edge_attr)


def test_empty_edge_list():
    model = AuthGNN(hidden_dim=64)

    node_x = torch.randn(5, 26)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.empty((0, 28))

    output = model(node_x, edge_index, edge_attr)

    assert output.shape == (5, 64)
    assert torch.isfinite(output).all()


def test_deterministic_evaluation(graph):
    node_x, edge_index, edge_attr = graph
    model = AuthGNN(hidden_dim=64)
    model.eval()

    output1 = model(node_x, edge_index, edge_attr)
    output2 = model(node_x, edge_index, edge_attr)

    assert torch.allclose(output1, output2)
