import pytest

from ledger import apply_discount, compound_interest, format_cents, split_bill


def test_format_cents() -> None:
    assert format_cents(1234) == "12.34"
    assert format_cents(5) == "0.05"
    assert format_cents(-5) == "-0.05"


def test_discount_rounds_to_nearest_cent() -> None:
    assert apply_discount(999, 10) == 899


def test_discount_is_clamped() -> None:
    assert apply_discount(1000, 150) == 0
    assert apply_discount(1000, -20) == 1000


def test_split_bill_adds_up_and_differs_by_one_cent_at_most() -> None:
    shares = split_bill(1000, 3)
    assert shares == [334, 333, 333]
    assert sum(shares) == 1000


def test_split_bill_needs_people() -> None:
    with pytest.raises(ValueError):
        split_bill(100, 0)


def test_compound_interest_monthly() -> None:
    assert compound_interest(100_000, 0.12, 1) == 112_683


def test_compound_interest_yearly() -> None:
    assert compound_interest(100_000, 0.10, 2, per_year=1) == 121_000
