from algos import binary_search, merge_intervals


def test_binary_search_finds_every_item() -> None:
    items = [1, 3, 5, 7, 9, 11]
    assert [binary_search(items, x) for x in items] == [0, 1, 2, 3, 4, 5]


def test_binary_search_missing_items() -> None:
    items = [1, 3, 5]
    assert [binary_search(items, x) for x in (0, 2, 4, 6)] == [-1, -1, -1, -1]


def test_binary_search_empty_and_single() -> None:
    assert binary_search([], 1) == -1
    assert binary_search([4], 4) == 0


def test_merge_overlapping_intervals() -> None:
    assert merge_intervals([(5, 8), (1, 3), (2, 4)]) == [(1, 4), (5, 8)]


def test_merge_touching_intervals() -> None:
    assert merge_intervals([(1, 2), (2, 5)]) == [(1, 5)]


def test_merge_contained_interval() -> None:
    assert merge_intervals([(1, 10), (2, 3)]) == [(1, 10)]
