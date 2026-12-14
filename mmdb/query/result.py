from dataclasses import dataclass, field


@dataclass
class QueryResult:
    plan_name: str
    plan_reason: str
    rows: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0       # search time only, excludes query embedding
    embedding_ms: float = 0.0
    candidates_examined: int = 0
    page_requests: int = 0        # buffer pool logical_requests consumed by this query
    physical_reads: int = 0
