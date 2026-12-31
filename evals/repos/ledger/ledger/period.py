"""Date periods."""

from datetime import date


def in_period(day: date, start: date, end: date) -> bool:
    """Whether ``day`` falls in the period, both ends included."""
    return start <= day <= end


def months_between(start: date, end: date) -> int:
    """Whole calendar months from ``start`` to ``end`` (a month counts only once
    its day of the month is reached)."""
    months = (end.year - start.year) * 12 + end.month - start.month
    if end.day < start.day:
        months -= 1
    return months
