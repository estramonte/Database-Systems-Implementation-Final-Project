"""The query language's AST. Grammar (documented again in the README and
the technical report):

    query      := GET int
                | DELETE int
                | FIND media_type [WHERE pred (AND pred)*] [SIMILAR TO target] [LIMIT int]
    media_type := IMAGE | AUDIO | VIDEO
    pred       := field (= | != | < | <= | > | >=) literal
    target     := 'file path' | #object_id
    literal    := 'string' | 'YYYY-MM-DD' | number
"""

from dataclasses import dataclass, field


@dataclass
class Predicate:
    field: str
    op: str  # one of = != < <= > >=
    value: object  # str | int | float


@dataclass
class SimilarToFile:
    path: str


@dataclass
class SimilarToObject:
    object_id: int


@dataclass
class GetQuery:
    object_id: int


@dataclass
class DeleteQuery:
    object_id: int


@dataclass
class FindQuery:
    media_type: str  # "image" | "audio" | "video"
    predicates: list[Predicate] = field(default_factory=list)
    similar_to: SimilarToFile | SimilarToObject | None = None
    limit: int = 10
