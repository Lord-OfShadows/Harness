"""Word-level helpers."""

SMALL_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "but",
    "by",
    "for",
    "in",
    "of",
    "on",
    "or",
    "the",
    "to",
}


def word_count(text: str) -> int:
    """Number of whitespace-separated words (tabs and newlines count as spaces)."""
    return len(text.split())


def truncate(text: str, limit: int, ellipsis: str = "...") -> str:
    """``text`` if it fits in ``limit`` characters, else cut so that the result,
    ellipsis included, is exactly ``limit`` characters long."""
    if len(text) <= limit:
        return text
    if limit <= len(ellipsis):
        return ellipsis[:limit]
    return text[: limit - len(ellipsis)] + ellipsis


def wrap(text: str, width: int) -> list[str]:
    """Greedy word wrap: lines of at most ``width`` characters (a longer word gets
    a line of its own)."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= width:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def title_case(text: str) -> str:
    """Capitalise each word except small words, which stay lowercase unless they
    are the first or last word."""
    words = text.lower().split()
    out = []
    for i, word in enumerate(words):
        if 0 < i < len(words) - 1 and word in SMALL_WORDS:
            out.append(word)
        else:
            out.append(word[:1].upper() + word[1:])
    return " ".join(out)
