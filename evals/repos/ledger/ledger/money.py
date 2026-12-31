"""Money arithmetic in integer cents."""


def format_cents(cents: int) -> str:
    """``1234`` -> ``"12.34"``, ``-5`` -> ``"-0.05"``."""
    sign = "-" if cents < 0 else ""
    whole, part = divmod(abs(cents), 100)
    return f"{sign}{whole}.{part:02d}"


def apply_discount(cents: int, percent: float) -> int:
    """The price after a ``percent`` discount, rounded to the nearest cent.

    The discount is clamped to 0..100, so the price never goes negative or up.
    """
    percent = min(max(percent, 0.0), 100.0)
    return round(cents * (100 - percent) / 100)


def split_bill(cents: int, people: int) -> list[int]:
    """Split ``cents`` into ``people`` shares that add up exactly; the first
    shares get the leftover cents, so shares differ by at most one cent."""
    if people < 1:
        raise ValueError("people must be at least 1")
    share, leftover = divmod(cents, people)
    return [share + 1 if i < leftover else share for i in range(people)]


def compound_interest(cents: int, annual_rate: float, years: int, per_year: int = 12) -> int:
    """The balance after ``years`` with interest compounded ``per_year`` times a
    year, rounded to the nearest cent."""
    periods = years * per_year
    return round(cents * (1 + annual_rate / per_year) ** periods)
