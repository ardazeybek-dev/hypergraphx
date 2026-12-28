import numpy as np
import pytest

from hypergraphx import Hypergraph
from hypergraphx.linalg.linalg import (
    adjacency_matrix_by_order,
    laplacian_matrix_by_order,
)

EDGES = [(0, 1), (1, 2), (0, 1, 2), (1, 2, 3)]


def _weighted():
    return Hypergraph(EDGES, weighted=True, weights=[3, 1, 2, 5])


@pytest.mark.parametrize("order", [1, 2])
def test_adjacency_by_order_counts_hyperedges_whatever_their_weight(order):
    adj = adjacency_matrix_by_order(_weighted(), order)
    expected = adjacency_matrix_by_order(Hypergraph(EDGES), order)
    assert np.array_equal(adj.toarray(), expected.toarray())


def test_adjacency_by_order_adds_up_to_the_adjacency():
    hypergraph = _weighted()
    total = sum(adjacency_matrix_by_order(hypergraph, order) for order in (1, 2))
    assert np.array_equal(total.toarray(), hypergraph.adjacency_matrix().toarray())


@pytest.mark.parametrize("order", [1, 2])
def test_laplacian_rows_of_weighted_hypergraph_sum_to_zero(order):
    laplacian = laplacian_matrix_by_order(_weighted(), order)
    assert np.allclose(laplacian.toarray().sum(axis=1), 0)
    expected = laplacian_matrix_by_order(Hypergraph(EDGES), order)
    assert np.allclose(laplacian.toarray(), expected.toarray())
