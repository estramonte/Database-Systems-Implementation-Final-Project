"""Hand-written tokenizer for the query language."""

import re
from dataclasses import dataclass

from mmdb.query.errors import QueryError

KEYWORDS = {
    "GET", "DELETE", "FIND", "IMAGE", "AUDIO", "VIDEO",
    "WHERE", "AND", "SIMILAR", "TO", "LIMIT",
}

_TOKEN_SPEC = [
    ("STRING", r"'(?:[^'\\]|\\.)*'"),
    ("NUMBER", r"-?\d+(?:\.\d+)?"),
    ("OP", r"!=|<=|>=|=|<|>"),
    ("HASH", r"#"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("WS", r"\s+"),
]
_MASTER_RE = re.compile("|".join(f"(?P<{name}>{pattern})" for name, pattern in _TOKEN_SPEC))


@dataclass
class Token:
    type: str
    value: str
    pos: int


def tokenize(text: str) -> list[Token]:
    tokens = []
    pos = 0
    while pos < len(text):
        m = _MASTER_RE.match(text, pos)
        if m is None:
            raise QueryError(f"unexpected character {text[pos]!r} at position {pos}")
        kind = m.lastgroup
        value = m.group()
        if kind != "WS":
            if kind == "IDENT" and value.upper() in KEYWORDS:
                tokens.append(Token(value.upper(), value.upper(), pos))
            else:
                tokens.append(Token(kind, value, pos))
        pos = m.end()
    tokens.append(Token("EOF", "", pos))
    return tokens
