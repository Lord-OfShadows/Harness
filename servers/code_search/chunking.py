"""Code-aware chunking: split one source file into functions, types and other pieces.

A chunk is the unit of retrieval: search ranks chunks, and the agent gets each one back
with a ``path:start-end`` citation. Chunks that follow the code's own structure (one
function, one type) are easier to rank and to read than fixed-size slices of lines.
Parsing uses tree-sitter (D-55).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import PurePosixPath

import tree_sitter as ts
import tree_sitter_go
import tree_sitter_python
from pydantic import BaseModel, ConfigDict

log = logging.getLogger(__name__)

CHUNKER_VERSION = 1
"""Bump whenever ``chunk_file``'s output changes: saved indexes from another version are
rebuilt."""
MAX_CHUNK_LINES = 120
"""A declaration longer than this is split into windows (see ``chunk_file``)."""
WINDOW_OVERLAP = 20
"""Lines shared by two neighbouring windows, so code at a boundary is in both."""

LANGUAGES = {".go": "go", ".py": "python"}
_RECEIVER_TYPE = re.compile(r"^\*?\s*([A-Za-z_]\w*)")


class Chunk(BaseModel):
    """One piece of one file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    """Repo-relative, with forward slashes: ``master/lease.go``."""
    start_line: int
    """1-based, inclusive."""
    end_line: int
    """1-based, inclusive."""
    kind: str
    """What the chunk is: ``function``, ``method``, ``type``, ``const``, ``var``,
    ``class``, ``block`` (code between declarations, e.g. imports) or ``window`` (a slice
    of a file that isn't parsed)."""
    name: str = ""
    """The declared name: ``Heartbeat``, ``Lease.Expired`` (Go receiver or Python class
    first), ``""`` for blocks and windows."""
    text: str
    """The chunk's lines, exactly as in the file (lines joined with ``\\n``)."""

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


def chunk_file(path: str, text: str) -> list[Chunk]:
    """Split one file into chunks, in file order.

    - **Go:** each top-level ``func``, method, ``type``, ``const`` and ``var`` declaration
      is one chunk, with the comment lines directly above it. A method's ``name`` is
      ``Receiver.Method`` (no ``*``, no type parameters). Grouped declarations
      (``const ( ... )``) are named after their first three names.
    - **Python:** each top-level function and class is one chunk, with its decorators and
      the comments directly above it. A class longer than ``MAX_CHUNK_LINES`` is split into
      its methods (``Class.method``) and ``class`` chunks for the code between them.
    - A declaration still longer than ``MAX_CHUNK_LINES`` becomes overlapping windows
      (``line_windows``) that keep its kind and name.
    - Lines between declarations become ``block`` chunks, trimmed of blank lines.
    - Other suffixes, and files with syntax errors, fall back to ``line_windows``.
    - An empty or whitespace-only file returns ``[]``. Never raises for bad input.
    """
    if not text.strip():
        return []
    language = LANGUAGES.get(PurePosixPath(path).suffix.lower())
    if language is None:
        return line_windows(path, text)
    try:
        tree = _parser(language).parse(text.encode("utf-8"))
        if tree.root_node.has_error:
            return line_windows(path, text)
        lines = _lines(text)
        spans = _declarations(tree.root_node.named_children, language)
        return _assemble(path, lines, spans, 0, len(lines) - 1, "block", "", language)
    except Exception:  # a parser bug must not stop the whole index
        log.warning("couldn't chunk %s by syntax; using line windows", path, exc_info=True)
        return line_windows(path, text)


def line_windows(
    path: str, text: str, *, first_line: int = 1, kind: str = "window", name: str = ""
) -> list[Chunk]:
    """Split ``text`` into windows of at most ``MAX_CHUNK_LINES`` lines, each starting
    ``MAX_CHUNK_LINES - WINDOW_OVERLAP`` lines after the previous one; the last ends at
    the last line. ``first_line`` is the file line number of ``text``'s first line.
    Blank-only windows are dropped."""
    lines = _lines(text)
    step = MAX_CHUNK_LINES - WINDOW_OVERLAP
    chunks: list[Chunk] = []
    start = 0
    while start < len(lines):
        end = min(start + MAX_CHUNK_LINES, len(lines))
        window = lines[start:end]
        if any(line.strip() for line in window):
            chunks.append(
                Chunk(
                    path=path,
                    start_line=first_line + start,
                    end_line=first_line + end - 1,
                    kind=kind,
                    name=name,
                    text="\n".join(window),
                )
            )
        if end == len(lines):
            break
        start += step
    return chunks


@dataclass(frozen=True)
class _Span:
    """A declaration's rows (0-based, inclusive), including its leading comments."""

    start: int
    end: int
    kind: str
    name: str
    node: ts.Node


@cache
def _parser(language: str) -> ts.Parser:
    grammar = tree_sitter_go.language() if language == "go" else tree_sitter_python.language()
    return ts.Parser(ts.Language(grammar))


def _lines(text: str) -> list[str]:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # the file's final newline doesn't start another line
    return lines


def _end_row(node: ts.Node) -> int:
    row = node.end_point.row
    if node.end_point.column == 0 and row > node.start_point.row:
        row -= 1  # a node ending at column 0 ends on the line before
    return row


def _declarations(nodes: Sequence[ts.Node], language: str, owner: str = "") -> list[_Span]:
    """The declarations among ``nodes`` (siblings, in order), each extended up over the
    run of comment lines that ends right above it. ``owner`` is the enclosing class."""
    spans: list[_Span] = []
    comment_start: int | None = None
    comment_end = -2
    for node in nodes:
        if node.type == "comment":
            if comment_start is None or node.start_point.row != comment_end + 1:
                comment_start = node.start_point.row
            comment_end = _end_row(node)
            continue
        described = _describe(node, language, owner)
        if described is not None:
            kind, name, inner = described
            start = node.start_point.row
            if comment_start is not None and comment_end == start - 1:
                start = comment_start
            spans.append(_Span(start, _end_row(node), kind, name, inner))
        comment_start, comment_end = None, -2
    return spans


def _describe(node: ts.Node, language: str, owner: str) -> tuple[str, str, ts.Node] | None:
    """``(kind, name, node)`` for a declaration; ``None`` for anything else. For a
    decorated Python definition, ``node`` is the definition inside the decorators."""
    if language == "go":
        return _describe_go(node)
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition")
        return _describe(inner, language, owner) if inner is not None else None
    name = _field_text(node, "name")
    qualified = f"{owner}.{name}" if owner else name
    if node.type == "function_definition":
        return ("method" if owner else "function", qualified, node)
    if node.type == "class_definition":
        return "class", qualified, node
    return None


def _describe_go(node: ts.Node) -> tuple[str, str, ts.Node] | None:
    kind = node.type.removesuffix("_declaration")
    if node.type == "function_declaration":
        return kind, _field_text(node, "name"), node
    if node.type == "method_declaration":
        method = _field_text(node, "name")
        receiver = _receiver_type(node)
        return kind, f"{receiver}.{method}" if receiver else method, node
    if node.type in ("type_declaration", "const_declaration", "var_declaration"):
        names = [
            child.text.decode("utf-8", errors="replace")
            for spec in node.named_children
            for child in spec.children_by_field_name("name")
            if child.text is not None
        ]
        shown = ", ".join(names[:3]) + (", ..." if len(names) > 3 else "")
        return kind, shown, node
    return None


def _receiver_type(method: ts.Node) -> str:
    receiver = method.child_by_field_name("receiver")
    if receiver is None:
        return ""
    for parameter in receiver.named_children:
        type_text = _field_text(parameter, "type")
        match = _RECEIVER_TYPE.match(type_text)
        if match:
            return match.group(1)
    return ""


def _field_text(node: ts.Node, field: str) -> str:
    child = node.child_by_field_name(field)
    if child is None or child.text is None:
        return ""
    return child.text.decode("utf-8", errors="replace")


def _assemble(
    path: str,
    lines: list[str],
    spans: list[_Span],
    low: int,
    high: int,
    gap_kind: str,
    gap_name: str,
    language: str,
) -> list[Chunk]:
    """Chunks for rows ``low..high``: one (or more) per span, and ``gap_kind`` chunks for
    the non-blank code between them."""
    chunks: list[Chunk] = []
    cursor = low
    for span in spans:
        if span.start > cursor:
            chunks += _gap(path, lines, cursor, span.start - 1, gap_kind, gap_name)
        chunks += _span_chunks(path, lines, span, language)
        cursor = max(cursor, span.end + 1)
    if cursor <= high:
        chunks += _gap(path, lines, cursor, high, gap_kind, gap_name)
    return chunks


def _gap(path: str, lines: list[str], low: int, high: int, kind: str, name: str) -> list[Chunk]:
    while low <= high and not lines[low].strip():
        low += 1
    while high >= low and not lines[high].strip():
        high -= 1
    if low > high:
        return []
    text = "\n".join(lines[low : high + 1])
    return line_windows(path, text, first_line=low + 1, kind=kind, name=name)


def _span_chunks(path: str, lines: list[str], span: _Span, language: str) -> list[Chunk]:
    text = "\n".join(lines[span.start : span.end + 1])
    if span.end - span.start + 1 <= MAX_CHUNK_LINES:
        return [
            Chunk(
                path=path,
                start_line=span.start + 1,
                end_line=span.end + 1,
                kind=span.kind,
                name=span.name,
                text=text,
            )
        ]
    body = span.node.child_by_field_name("body") if span.kind == "class" else None
    if body is not None:
        methods = _declarations(body.named_children, language, owner=span.name)
        return _assemble(path, lines, methods, span.start, span.end, "class", span.name, language)
    return line_windows(path, text, first_line=span.start + 1, kind=span.kind, name=span.name)
