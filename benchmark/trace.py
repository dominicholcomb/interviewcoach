"""TraceWriter: append-only JSONL emitter matching benchmark/CONTRACT.md.

One writer per benchmark run, one JSONL file per run. Records are flushed as they
are written so a partial run is still parseable. Keep in sync with CONTRACT.md.
"""
import json
import threading

SCHEMA_VERSION = 1


class TraceWriter:
    """Writes typed JSON records, one per line, to a run's trace file.

    Writes are serialized with a lock because the evaluator swarm and the callback
    handler fire from multiple coroutines.
    """

    def __init__(self, path, run_id):
        self.path = str(path)
        self.run_id = run_id
        self._lock = threading.Lock()
        self._fh = open(self.path, "w", encoding="utf-8")

    def write(self, record: dict) -> None:
        """Append one record. `run_id` is injected if absent."""
        record.setdefault("run_id", self.run_id)
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    # Typed emitters, one per record type in CONTRACT.md section 1.

    def run_meta(self, **fields) -> None:
        rec = {"type": "run_meta", "run_id": self.run_id,
               "schema_version": SCHEMA_VERSION}
        rec.update(fields)
        self.write(rec)

    def turn(self, **fields) -> None:
        self.write({"type": "turn", **fields})

    def llm_call(self, **fields) -> None:
        self.write({"type": "llm_call", **fields})

    def tool_call(self, **fields) -> None:
        self.write({"type": "tool_call", **fields})

    def swarm(self, **fields) -> None:
        self.write({"type": "swarm", **fields})

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
