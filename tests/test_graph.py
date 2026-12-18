
from pathlib import Path

import networkx as nx

from sparse_vs_dense.graph import adjacency_matrix, load_directed_graph


def test_load_directed_graph(tmp_path: Path) -> None:
    edge_file = tmp_path / "edges.txt"
    edge_file.write_text("0 1\n1 2\n2 0\n")

    graph = load_directed_graph(edge_file)

    assert isinstance(graph, nx.DiGraph)
    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == 3
    assert graph.has_edge(0, 1)
    assert not graph.has_edge(1, 0)


def test_load_directed_graph_with_self_loops(tmp_path: Path) -> None:
    edge_file = tmp_path / "edges.txt"
    edge_file.write_text("0 0\n0 1\n1 1\n")

    graph = load_directed_graph(edge_file)

    assert nx.number_of_selfloops(graph) == 2


def test_load_directed_graph_empty_file(tmp_path: Path) -> None:
    edge_file = tmp_path / "empty.txt"
    edge_file.write_text("")

    graph = load_directed_graph(edge_file)

    assert graph.number_of_nodes() == 0
    assert graph.number_of_edges() == 0



def test_adjacency_matrix_preserves_edge_direction(
    tmp_path: Path,
) -> None:
    edge_file = tmp_path / "edges.txt"
    edge_file.write_text("0 1\n1 2\n")

    graph = load_directed_graph(edge_file)
    matrix = adjacency_matrix(graph)

    assert matrix.shape == (3, 3)
    assert matrix[0, 1] == 1
    assert matrix[1, 2] == 1
    assert matrix[1, 0] == 0


def test_adjacency_matrix_preserves_self_loops(
    tmp_path: Path,
) -> None:
    edge_file = tmp_path / "edges.txt"
    edge_file.write_text("0 0\n0 1\n1 1\n")

    graph = load_directed_graph(edge_file)
    matrix = adjacency_matrix(graph)

    assert matrix[0, 0] == 1
    assert matrix[1, 1] == 1
    assert matrix.nnz == 3
