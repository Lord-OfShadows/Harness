"""Parsing one CSV line."""


def parse_csv_line(line: str, sep: str = ",") -> list[str]:
    """Split one CSV line into fields.

    A field may be wrapped in double quotes, so it can contain ``sep``; inside
    quotes, two double quotes stand for one. Whitespace is kept as it is.
    """
    fields: list[str] = []
    field: list[str] = []
    in_quotes = False
    i = 0
    while i < len(line):
        char = line[i]
        if in_quotes:
            if char == '"':
                if i + 1 < len(line) and line[i + 1] == '"':
                    field.append('"')
                    i += 1
                else:
                    in_quotes = False
            else:
                field.append(char)
        elif char == '"':
            in_quotes = True
        elif char == sep:
            fields.append("".join(field))
            field = []
        else:
            field.append(char)
        i += 1
    fields.append("".join(field))
    return fields
