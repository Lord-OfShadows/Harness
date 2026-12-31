from textkit import parse_csv_line


def test_plain_fields() -> None:
    assert parse_csv_line("a,b,c") == ["a", "b", "c"]


def test_quoted_field_with_separator() -> None:
    assert parse_csv_line('name,"Smith, John",42') == ["name", "Smith, John", "42"]


def test_escaped_quotes() -> None:
    assert parse_csv_line('"say ""hi""",x') == ['say "hi"', "x"]


def test_empty_fields() -> None:
    assert parse_csv_line(",a,,") == ["", "a", "", ""]


def test_other_separator() -> None:
    assert parse_csv_line("a;b;c", sep=";") == ["a", "b", "c"]
