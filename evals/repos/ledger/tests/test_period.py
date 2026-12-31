from datetime import date

from ledger import in_period, months_between


def test_in_period_includes_both_ends() -> None:
    start, end = date(2026, 1, 1), date(2026, 1, 31)
    assert in_period(start, start, end)
    assert in_period(end, start, end)
    assert not in_period(date(2026, 2, 1), start, end)


def test_months_between_whole_months() -> None:
    assert months_between(date(2026, 1, 15), date(2026, 3, 15)) == 2


def test_months_between_counts_a_month_only_once_reached() -> None:
    assert months_between(date(2026, 1, 15), date(2026, 3, 14)) == 1


def test_months_between_across_years() -> None:
    assert months_between(date(2025, 11, 1), date(2026, 2, 1)) == 3
