from textkit import slugify


def test_slugify_basic() -> None:
    assert slugify("Hello, World!") == "hello-world"


def test_slugify_keeps_digits() -> None:
    assert slugify("Top 10 tips for 2026") == "top-10-tips-for-2026"


def test_slugify_removes_accents() -> None:
    assert slugify("Café crème") == "cafe-creme"


def test_slugify_collapses_separators() -> None:
    assert slugify("  a -- b __ c  ") == "a-b-c"


def test_slugify_max_length_has_no_trailing_hyphen() -> None:
    assert slugify("abc def ghi", max_length=4) == "abc"
