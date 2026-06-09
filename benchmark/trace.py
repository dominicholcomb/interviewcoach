"""TraceWriter: append-only JSONL emitter matching benchmark/CONTRACT.md.

One writer per benchmark run, one JSONL file per run. Records are flushed as they
are written so a partial run is still parseable. Keep in sync with CONTRACT.md.
"""
import json
import threading

SCHEMA_VERSION = 1

# vLLM Prometheus metric names we care about for the paper.
_METRICS_OF_INTEREST = {
    "vllm:gpu_cache_usage_perc",          # KV-cache utilization %
    "vllm:prefix_cache_hit_rate",         # prefix cache hit rate (0-1)
    "vllm:generation_tokens_total",       # cumulative tokens generated
    "vllm:prompt_tokens_total",           # cumulative prompt tokens processed
    "vllm:time_to_first_token_seconds_sum",   # TTFT sum (divide by count for mean)
    "vllm:time_to_first_token_seconds_count",
    "vllm:e2e_request_latency_seconds_sum",
    "vllm:e2e_request_latency_seconds_count",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
}


def _parse_metrics(raw: str) -> dict:
    """Extract scalar values from Prometheus text format.

    Only pulls the metrics we care about. Ignores histograms (bucket lines) and
    labels other than model_name — we only serve one model per server.
    """
    out = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Match lines like: metric_name{labels} value
        # or: metric_name value
        parts = line.split()
        if len(parts) < 2:
            continue
        raw_name = parts[0]
        # Strip label block to get the base metric name
        base = raw_name.split("{")[0]
        if base not in _METRICS_OF_INTEREST:
            continue
        # Skip histogram bucket lines
        if "_bucket" in base or "_created" in base:
            continue
        try:
            out[base] = float(parts[-1])
        except ValueError:
            pass
    return out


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

    def vllm_metrics(self, when: str, raw: str) -> None:
        """Snapshot of the vLLM /metrics Prometheus endpoint.

        `when` is "before" or "after" the run. `raw` is the full text response.
        Key scalar metrics are parsed out so the analysis can read them without
        a Prometheus library.
        """
        self.write({"type": "vllm_metrics", "when": when,
                    "parsed": _parse_metrics(raw), "raw": raw})

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
