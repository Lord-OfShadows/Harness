from datetime import date

import pytest

from ledger import Account
from ledger.account import InsufficientFunds

D1, D2, D3 = date(2026, 1, 1), date(2026, 1, 15), date(2026, 2, 1)


def test_balance_adds_deposits_and_subtracts_withdrawals() -> None:
    account = Account("ana")
    account.deposit(D1, 10_000)
    account.withdraw(D2, 2_500)
    assert account.balance() == 7_500


def test_balance_until_a_day_includes_that_day() -> None:
    account = Account("ana")
    account.deposit(D1, 100)
    account.deposit(D2, 200)
    account.deposit(D3, 400)
    assert account.balance(until=D2) == 300


def test_withdraw_past_zero_without_overdraft_fails() -> None:
    account = Account("ana")
    account.deposit(D1, 100)
    with pytest.raises(InsufficientFunds):
        account.withdraw(D2, 101)


def test_overdraft_allows_going_negative_up_to_the_limit() -> None:
    account = Account("ana", overdraft_limit=500)
    account.withdraw(D1, 500)
    assert account.balance() == -500
    with pytest.raises(InsufficientFunds):
        account.withdraw(D2, 1)


def test_amounts_must_be_positive() -> None:
    account = Account("ana")
    with pytest.raises(ValueError):
        account.deposit(D1, 0)
    with pytest.raises(ValueError):
        account.withdraw(D1, -5)
