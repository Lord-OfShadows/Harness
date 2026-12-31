import pytest

from algos import CycleError, shortest_path, topological_sort

GRAPH = {"a": ["b", "c"], "b": ["d"], "c": ["d", "e"], "d": ["f"], "e": ["f"], "f": []}


def test_shortest_path_by_edges() -> None:
    assert shortest_path(GRAPH, "a", "f") == ["a", "b", "d", "f"]


def test_shortest_path_to_self() -> None:
    assert shortest_path(GRAPH, "c", "c") == ["c"]


def test_shortest_path_unreachable() -> None:
    assert shortest_path(GRAPH, "f", "a") == []


def test_shortest_path_with_cycle_terminates() -> None:
    graph = {"a": ["b"], "b": ["a", "c"], "c": []}
    assert shortest_path(graph, "a", "c") == ["a", "b", "c"]


def test_topological_sort_orders_edges_and_breaks_ties_alphabetically() -> None:
    assert topological_sort({"b": ["c"], "a": ["c"], "c": []}) == ["a", "b", "c"]


def test_topological_sort_includes_nodes_only_seen_as_targets() -> None:
    assert topological_sort({"x": ["y"]}) == ["x", "y"]


def test_topological_sort_detects_cycles() -> None:
    with pytest.raises(CycleError):
        topological_sort({"a": ["b"], "b": ["c"], "c": ["a"]})
