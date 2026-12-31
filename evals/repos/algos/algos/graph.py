"""Graphs as adjacency dicts: ``{node: [neighbours]}``."""

from collections import deque
from collections.abc import Mapping, Sequence


class CycleError(ValueError):
    pass


def shortest_path(graph: Mapping[str, Sequence[str]], start: str, goal: str) -> list[str]:
    """The shortest path from ``start`` to ``goal`` by number of edges, as a list
    of nodes from start to goal; ``[]`` if there is none."""
    previous: dict[str, str | None] = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            path = []
            current: str | None = node
            while current is not None:
                path.append(current)
                current = previous[current]
            return path[::-1]
        for neighbour in graph.get(node, ()):
            if neighbour not in previous:
                previous[neighbour] = node
                queue.append(neighbour)
    return []


def topological_sort(graph: Mapping[str, Sequence[str]]) -> list[str]:
    """Nodes ordered so every edge goes from earlier to later; ties are broken
    alphabetically. Raises ``CycleError`` if the graph has a cycle."""
    nodes = set(graph) | {n for targets in graph.values() for n in targets}
    incoming = dict.fromkeys(nodes, 0)
    for targets in graph.values():
        for target in targets:
            incoming[target] += 1
    ready = sorted(n for n in nodes if incoming[n] == 0)
    order = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for target in graph.get(node, ()):
            incoming[target] -= 1
            if incoming[target] == 0:
                ready.append(target)
                ready.sort()
    if len(order) != len(nodes):
        raise CycleError("the graph has a cycle")
    return order
