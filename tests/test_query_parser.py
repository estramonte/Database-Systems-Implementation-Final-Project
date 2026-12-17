import pytest

from mmdb.query.ast import (
    DeleteQuery, FindQuery, GetQuery, Predicate, SimilarToFile, SimilarToObject,
)
from mmdb.query.errors import QueryError
from mmdb.query.parser import parse_query


def test_get_query():
    assert parse_query("GET 513") == GetQuery(object_id=513)


def test_delete_query():
    assert parse_query("DELETE 42") == DeleteQuery(object_id=42)


def test_find_with_where_and_limit():
    q = parse_query("FIND IMAGE WHERE taxon_group = 'Amphibia' LIMIT 20")
    assert q == FindQuery(
        media_type="image",
        predicates=[Predicate(field="taxon_group", op="=", value="Amphibia")],
        similar_to=None,
        limit=20,
    )


def test_find_with_numeric_predicate_default_limit():
    q = parse_query("FIND AUDIO WHERE duration < 30")
    assert q.limit == 10
    assert q.predicates == [Predicate(field="duration", op="<", value=30)]


def test_find_similar_to_file():
    q = parse_query("FIND IMAGE SIMILAR TO 'query.jpg' LIMIT 10")
    assert q.similar_to == SimilarToFile(path="query.jpg")
    assert q.predicates == []


def test_find_similar_to_object_id():
    q = parse_query("FIND IMAGE SIMILAR TO #513 LIMIT 5")
    assert q.similar_to == SimilarToObject(object_id=513)


def test_find_video_parses_syntactically():
    # The parser accepts VIDEO (it's valid grammar); the executor is what
    # rejects it with a "not supported" error.
    q = parse_query("FIND VIDEO WHERE duration < 60 SIMILAR TO 'example.mp4' LIMIT 20")
    assert q.media_type == "video"


def test_find_multiple_predicates_and_similar_to():
    q = parse_query(
        "FIND AUDIO WHERE taxon_group = 'Unknown' AND timestamp >= '2026-01-01' "
        "SIMILAR TO 'sample.wav' LIMIT 5"
    )
    assert q.predicates == [
        Predicate(field="taxon_group", op="=", value="Unknown"),
        Predicate(field="timestamp", op=">=", value="2026-01-01"),
    ]
    assert q.similar_to == SimilarToFile(path="sample.wav")
    assert q.limit == 5


def test_all_comparison_operators_accepted():
    for op in ["=", "!=", "<", "<=", ">", ">="]:
        q = parse_query(f"FIND IMAGE WHERE width {op} 10")
        assert q.predicates[0].op == op


@pytest.mark.parametrize("text", [
    "",
    "FIND",
    "FIND BANANA",
    "FIND IMAGE WHERE",
    "FIND IMAGE WHERE taxon_group ~ 'Amphibia'",
    "FIND IMAGE LIMIT",
    "FIND IMAGE LIMIT 3.5",
    "GET",
    "GET abc",
    "GET 5.5",
    "FIND IMAGE SIMILAR TO",
    "FIND IMAGE SIMILAR 'x.jpg'",
    "DELETE",
    "FIND OBJECT WHERE object_id = 1",
    "garbage query text",
])
def test_malformed_queries_raise_query_error_not_traceback(text):
    with pytest.raises(QueryError):
        parse_query(text)


def test_case_insensitive_keywords():
    q = parse_query("find image where taxon_group = 'Amphibia' limit 5")
    assert q.media_type == "image"
    assert q.limit == 5


def test_negative_number_literals_for_lat_lng_ranges():
    q = parse_query("FIND IMAGE WHERE lat >= 33.5 AND lng < -117.75 AND lng>-118.1 LIMIT 5")
    assert q.predicates == [
        Predicate(field="lat", op=">=", value=33.5),
        Predicate(field="lng", op="<", value=-117.75),
        Predicate(field="lng", op=">", value=-118.1),
    ]


def test_taxon_group_hybrid_query_parses():
    q = parse_query("FIND AUDIO WHERE taxon_group = 'Amphibia' AND duration <= 30 SIMILAR TO 'sample.wav' LIMIT 5")
    assert q.media_type == "audio"
    assert q.predicates[0] == Predicate(field="taxon_group", op="=", value="Amphibia")
    assert q.similar_to == SimilarToFile(path="sample.wav")
