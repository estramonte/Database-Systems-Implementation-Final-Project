"""The `python -m mmdb` command-line interface: a `db>` REPL over the
query language, plus `.set` for strategy/ANN-config overrides and
`EXPLAIN <query>` for inspecting the planner's choice without running it.
"""

import argparse
import os
import sys

from mmdb.config import SCALES, SCALES_DIR
from mmdb.engine import VALID_STRATEGIES, Engine
from mmdb.query.errors import QueryError
from mmdb.query.result import QueryResult
from mmdb.query.runner import explain_query, run_query
from mmdb.vectorsearch.ann import CONFIGS

HELP = """\
Commands:
  GET <id>                                    point lookup by object id
  DELETE <id>                                  tombstone an object
  FIND IMAGE|AUDIO [WHERE pred (AND pred)*] [SIMILAR TO 'path'|#id] [LIMIT k]
  EXPLAIN <query>                              show the chosen plan, don't run it
  .set strategy auto|scan|index|exact|ann|filter_first|vector_first
  .set ann A|B
  .help                                        show this message
  .exit                                        quit
"""


def format_row(row: dict) -> str:
    if "deleted" in row and "media_type" not in row:  # DELETE's result row
        return f"  #{row['object_id']}  deleted={row['deleted']}"
    parts = [f"#{row['object_id']}", row["media_type"], row["physical_location"]]
    if "similarity" in row:
        parts.append(f"similarity={row['similarity']:.4f}")
    skip = {"object_id", "media_type", "physical_location", "vector_slot", "similarity"}
    extra = ", ".join(f"{k}={v}" for k, v in row.items() if k not in skip)
    if extra:
        parts.append(extra)
    return "  " + "  ".join(parts)


def print_result(result: QueryResult) -> None:
    print(f"plan: {result.plan_name}  ({result.plan_reason})")
    for row in result.rows:
        print(format_row(row))
    if not result.rows:
        print("  (no results)")
    print(
        f"latency: {result.latency_ms:.3f} ms"
        + (f"  embedding: {result.embedding_ms:.3f} ms" if result.embedding_ms else "")
        + f"  candidates examined: {result.candidates_examined}"
        + f"  page requests: {result.page_requests} ({result.physical_reads} physical reads)"
    )


def handle_dot_command(line: str, engine: Engine) -> bool:
    """Returns True if `line` was a `.` command (handled or rejected)."""
    parts = line.split()
    if parts[0] == ".exit":
        return True
    if parts[0] == ".help":
        print(HELP)
        return True
    if parts[0] == ".set" and len(parts) == 3 and parts[1] == "strategy":
        if parts[2] not in VALID_STRATEGIES:
            print(f"error: unknown strategy {parts[2]!r}; choose from {sorted(VALID_STRATEGIES)}")
        else:
            engine.set_strategy(parts[2])
            print(f"strategy set to {parts[2]!r}")
        return True
    if parts[0] == ".set" and len(parts) == 3 and parts[1] == "ann":
        if parts[2] not in CONFIGS:
            print(f"error: unknown ANN config {parts[2]!r}; choose from {sorted(CONFIGS)}")
        else:
            engine.set_ann_config(parts[2])
            print(f"ANN config set to {parts[2]!r}")
        return True
    print(f"error: unrecognized command {line!r} (try .help)")
    return True


def run_repl(engine: Engine, input_stream=None) -> None:
    print("mmdb -- multimodal database engine. Type .help for commands, .exit to quit.")
    stream = input_stream or sys.stdin
    interactive = stream.isatty() if hasattr(stream, "isatty") else False
    while True:
        if interactive or input_stream is None:
            try:
                line = input("db> ")
            except EOFError:
                print()
                break
        else:
            line = stream.readline()
            if not line:
                break
            print(f"db> {line.rstrip()}")
        line = line.strip()
        if not line:
            continue
        if line.startswith("."):
            if handle_dot_command(line, engine) and line.split()[0] == ".exit":
                break
            continue

        explain = False
        if line[:8].upper() == "EXPLAIN ":
            explain = True
            line = line[8:].strip()

        try:
            if explain:
                plan = explain_query(line, engine)
                print(f"plan: {plan.name}  ({plan.reason})")
            else:
                result = run_query(line, engine)
                print_result(result)
        except QueryError as exc:
            print(f"error: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="mmdb query REPL")
    parser.add_argument("--scale", choices=sorted(SCALES, key=SCALES.get), default=None,
                        help="open the catalog built by `scripts/ingest.py --scale ...` "
                             "(default: data/catalog + data/indexes)")
    args = parser.parse_args()
    if args.scale:
        scale_dir = os.path.join(SCALES_DIR, args.scale)
        if not os.path.isdir(scale_dir):
            sys.exit(f"no catalog at {scale_dir}; run: python scripts/ingest.py --scale {args.scale}")
        engine = Engine(catalog_dir=os.path.join(scale_dir, "catalog"), index_dir=os.path.join(scale_dir, "indexes"))
    else:
        engine = Engine()
    try:
        run_repl(engine)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
