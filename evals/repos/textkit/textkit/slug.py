"""URL slugs."""

import re
import unicodedata


def slugify(text: str, max_length: int = 50) -> str:
    """Lowercase ASCII words and digits joined by single hyphens.

    Accents are removed ("Café" -> "cafe"); the result is cut at ``max_length``
    without leaving a trailing hyphen.
    """
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z0-9]+", ascii_text.lower())
    slug = "-".join(words)
    return slug[:max_length].rstrip("-")
