"""Predicate coercion and evaluation against a result dict (as produced by
`mmdb.catalog.record_to_dict`)."""

import calendar
import operator
from datetime import datetime

from mmdb.query.ast import Predicate
from mmdb.query.errors import QueryError

_OPS = {
    "=": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def parse_date_literal(text: str) -> int:
    try:
        dt = datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        raise QueryError(f"invalid date literal {text!r}; expected 'YYYY-MM-DD'")
    return calendar.timegm(dt.timetuple())


def coerce_value(field: str, value):
    """Dates are written as plain quoted strings; only the `timestamp`
    field is interpreted as a date and converted to an epoch int."""
    if field == "timestamp" and isinstance(value, str):
        return parse_date_literal(value)
    return value


def matches(predicates: list[Predicate], row: dict) -> bool:
    for pred in predicates:
        if pred.field not in row:
            return False
        lhs = row[pred.field]
        rhs = coerce_value(pred.field, pred.value)
        try:
            if not _OPS[pred.op](lhs, rhs):
                return False
        except TypeError:
            return False
    return True
