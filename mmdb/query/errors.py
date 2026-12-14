class QueryError(Exception):
    """A query the user typed is malformed. Always caught by the CLI and
    shown as a short message -- never as a Python traceback."""
