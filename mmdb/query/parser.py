"""Recursive-descent parser for the query language (see ast.py for the
grammar). No parser generator -- a hand-written parser is explicitly
acceptable per the project spec.
"""

from mmdb.query.ast import (
    DeleteQuery, FindQuery, GetQuery, Predicate, SimilarToFile, SimilarToObject,
)
from mmdb.query.errors import QueryError
from mmdb.query.lexer import Token, tokenize

_OPS = {"=", "!=", "<", "<=", ">", ">="}
_MEDIA_TYPES = {"IMAGE": "image", "AUDIO": "audio", "VIDEO": "video"}


class Parser:
    def __init__(self, tokens: list[Token]):
        self._tokens = tokens
        self._i = 0

    def _peek(self) -> Token:
        return self._tokens[self._i]

    def _advance(self) -> Token:
        tok = self._tokens[self._i]
        self._i += 1
        return tok

    def _expect(self, type_: str) -> Token:
        tok = self._peek()
        if tok.type != type_:
            raise QueryError(f"expected {type_} but found {tok.value or 'end of input'!r}")
        return self._advance()

    def _at(self, type_: str) -> bool:
        return self._peek().type == type_

    def parse(self):
        tok = self._peek()
        if tok.type == "GET":
            return self._parse_get()
        if tok.type == "DELETE":
            return self._parse_delete()
        if tok.type == "FIND":
            return self._parse_find()
        raise QueryError(f"expected GET, DELETE or FIND but found {tok.value or 'end of input'!r}")

    def _parse_get(self) -> GetQuery:
        self._expect("GET")
        object_id = self._parse_int()
        self._expect("EOF")
        return GetQuery(object_id=object_id)

    def _parse_delete(self) -> DeleteQuery:
        self._expect("DELETE")
        object_id = self._parse_int()
        self._expect("EOF")
        return DeleteQuery(object_id=object_id)

    def _parse_find(self) -> FindQuery:
        self._expect("FIND")
        media_tok = self._advance()
        if media_tok.type not in _MEDIA_TYPES:
            raise QueryError(f"expected IMAGE, AUDIO or VIDEO after FIND but found {media_tok.value!r}")
        media_type = _MEDIA_TYPES[media_tok.type]

        predicates = []
        if self._at("WHERE"):
            self._advance()
            predicates.append(self._parse_predicate())
            while self._at("AND"):
                self._advance()
                predicates.append(self._parse_predicate())

        similar_to = None
        if self._at("SIMILAR"):
            self._advance()
            self._expect("TO")
            similar_to = self._parse_target()

        limit = 10
        if self._at("LIMIT"):
            self._advance()
            limit = self._parse_int()

        self._expect("EOF")
        return FindQuery(media_type=media_type, predicates=predicates, similar_to=similar_to, limit=limit)

    def _parse_predicate(self) -> Predicate:
        field_tok = self._advance()
        if field_tok.type != "IDENT":
            raise QueryError(f"expected a field name but found {field_tok.value!r}")
        field_name = field_tok.value
        op_tok = self._expect("OP")
        if op_tok.value not in _OPS:
            raise QueryError(f"unsupported operator {op_tok.value!r}")
        value = self._parse_literal()
        return Predicate(field=field_name, op=op_tok.value, value=value)

    def _parse_literal(self):
        tok = self._peek()
        if tok.type == "STRING":
            self._advance()
            return tok.value[1:-1].replace("\\'", "'")
        if tok.type == "NUMBER":
            self._advance()
            return float(tok.value) if "." in tok.value else int(tok.value)
        raise QueryError(f"expected a string or number literal but found {tok.value or 'end of input'!r}")

    def _parse_target(self):
        tok = self._peek()
        if tok.type == "STRING":
            self._advance()
            return SimilarToFile(path=tok.value[1:-1].replace("\\'", "'"))
        if tok.type == "HASH":
            self._advance()
            return SimilarToObject(object_id=self._parse_int())
        raise QueryError(f"expected 'path' or #object_id after SIMILAR TO but found {tok.value or 'end of input'!r}")

    def _parse_int(self) -> int:
        tok = self._expect("NUMBER")
        if "." in tok.value:
            raise QueryError(f"expected an integer but found {tok.value!r}")
        return int(tok.value)


def parse_query(text: str):
    tokens = tokenize(text.strip())
    if len(tokens) == 1:  # just EOF
        raise QueryError("empty query")
    return Parser(tokens).parse()
