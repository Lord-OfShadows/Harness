from textkit import title_case, truncate, word_count, wrap


def test_word_count_counts_tabs_and_newlines() -> None:
    assert word_count("one two\tthree\nfour  five") == 5


def test_word_count_empty() -> None:
    assert word_count("   ") == 0


def test_truncate_short_text_unchanged() -> None:
    assert truncate("hello", 5) == "hello"


def test_truncate_result_has_exact_length() -> None:
    result = truncate("hello world", 8)
    assert result == "hello..."
    assert len(result) == 8


def test_truncate_tiny_limit() -> None:
    assert truncate("hello world", 2) == ".."


def test_wrap_fills_lines_up_to_width() -> None:
    assert wrap("the quick brown fox jumps", 10) == ["the quick", "brown fox", "jumps"]


def test_wrap_line_may_be_exactly_width() -> None:
    assert wrap("abcde fghij", 11) == ["abcde fghij"]


def test_wrap_long_word_alone() -> None:
    assert wrap("a extraordinarily b", 5) == ["a", "extraordinarily", "b"]


def test_title_case_small_words() -> None:
    assert title_case("the lord of the rings") == "The Lord of the Rings"


def test_title_case_last_small_word_capitalised() -> None:
    assert title_case("what are you looking at") == "What Are You Looking At"
