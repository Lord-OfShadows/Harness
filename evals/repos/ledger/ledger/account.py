"""Accounts and their transactions."""

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class Transaction:
    day: date
    amount: int
    """Cents: positive for a deposit, negative for a withdrawal."""
    memo: str = ""


class InsufficientFunds(Exception):
    pass


@dataclass
class Account:
    owner: str
    overdraft_limit: int = 0
    """How far below zero the balance may go, in cents (0: not at all)."""
    transactions: list[Transaction] = field(default_factory=list)

    def balance(self, until: date | None = None) -> int:
        """The balance in cents, counting only transactions on or before ``until``."""
        return sum(t.amount for t in self.transactions if until is None or t.day <= until)

    def deposit(self, day: date, cents: int, memo: str = "") -> None:
        if cents <= 0:
            raise ValueError("a deposit must be positive")
        self.transactions.append(Transaction(day, cents, memo))

    def withdraw(self, day: date, cents: int, memo: str = "") -> None:
        """Take money out; raises ``InsufficientFunds`` past the overdraft limit."""
        if cents <= 0:
            raise ValueError("a withdrawal must be positive")
        if self.balance() - cents < -self.overdraft_limit:
            raise InsufficientFunds(f"{self.owner} can't withdraw {cents} cents")
        self.transactions.append(Transaction(day, -cents, memo))
