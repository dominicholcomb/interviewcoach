"""BenchmarkCallback: LangChain callback handler that records timing and tokens.

Attached to the graph during a benchmark run, it emits llm_call and tool_call trace
records (CONTRACT.md sections 1.3-1.4). The turn rollups and swarm records are
written by the runner and evaluator layers, which have the session-level context
the callback lacks.

Timing uses a monotonic clock keyed by each call's run_id (a UUID LangChain assigns
per call) so concurrent evaluator calls don't clobber each other. TTFT comes from
the first on_llm_new_token; if the backend doesn't stream tokens through callbacks,
ttft is omitted and prefill/decode is reported as unavailable.
"""
import time
from collections import defaultdict

from langchain_core.callbacks import BaseCallbackHandler


def _usage_from_response(response) -> tuple[int, int]:
    """Best-effort (prompt_tokens, completion_tokens) across backend shapes.

    OpenAI/vLLM put usage under llm_output["token_usage"]; Bedrock attaches
    usage_metadata to the AIMessage generations. Returns (0, 0) when unavailable.
    """
    out = getattr(response, "llm_output", None) or {}
    usage = out.get("token_usage") or out.get("usage") or {}
    pt = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
    ct = usage.get("completion_tokens") or usage.get("output_tokens") or 0
    if pt or ct:
        return int(pt), int(ct)
    # Fall back to per-generation usage_metadata (Bedrock message-level usage).
    try:
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                um = getattr(msg, "usage_metadata", None)
                if um:
                    return int(um.get("input_tokens", 0)), int(um.get("output_tokens", 0))
    except Exception:
        pass
    return 0, 0


class BenchmarkCallback(BaseCallbackHandler):
    """Emits llm_call and tool_call records to a TraceWriter.

    role_for(model_name) maps a model id to "orchestrator" or "evaluator".
    current_turn() returns the active 0-based turn index. Both are injected by the
    runner so records can be tagged and joined to turns.
    """

    def __init__(self, writer, role_for, current_turn):
        self.writer = writer
        self.role_for = role_for
        self.current_turn = current_turn
        self._llm = {}   # run_id -> {t0, ttft, node, model}
        self._tool = {}  # run_id -> {t0, name}
        self.reset_turn()

    def reset_turn(self) -> None:
        """Zero the per-turn tally. The runner calls this before each turn."""
        self.tally = defaultdict(int)        # prompt_tokens, completion_tokens, n_agent_steps
        self.tally_tools = []                 # tool names called this turn

    def on_chat_model_start(self, serialized, messages, *, run_id, **kw):
        model = (serialized or {}).get("kwargs", {}).get("model") or \
                (kw.get("metadata") or {}).get("ls_model_name") or ""
        node = (kw.get("metadata") or {}).get("langgraph_node")
        self._llm[run_id] = {"t0": time.monotonic(), "ttft": None,
                             "node": node, "model": model}

    def on_llm_new_token(self, token, *, run_id, **kw):
        st = self._llm.get(run_id)
        if st and st["ttft"] is None:
            st["ttft"] = time.monotonic() - st["t0"]

    def on_llm_end(self, response, *, run_id, **kw):
        st = self._llm.pop(run_id, None)
        if st is None:
            return
        elapsed = time.monotonic() - st["t0"]
        pt, ct = _usage_from_response(response)
        role = _role_for_node(st["node"], st["model"], self.role_for)
        rec = {
            "turn_index": self.current_turn(),
            "role": role,
            "node": st["node"],
            "elapsed": round(elapsed, 4),
            "prompt_tokens": pt,
            "completion_tokens": ct,
        }
        if st["ttft"] is not None:
            rec["ttft"] = round(st["ttft"], 4)
            decode_t = elapsed - st["ttft"]
            if ct and decode_t > 0:
                rec["decode_tps"] = round(ct / decode_t, 2)
        self.writer.llm_call(**rec)
        # Roll into the per-turn tally the runner reads for its turn record.
        self.tally["prompt_tokens"] += pt
        self.tally["completion_tokens"] += ct
        if role == "orchestrator":
            self.tally["n_agent_steps"] += 1
            # First orchestrator prompt of the turn approximates the entering context.
            if "context_tokens_at_turn_start" not in self.tally:
                self.tally["context_tokens_at_turn_start"] = pt

    def on_llm_error(self, error, *, run_id, **kw):
        self._llm.pop(run_id, None)

    def on_tool_start(self, serialized, input_str, *, run_id, **kw):
        name = (serialized or {}).get("name") or "tool"
        self._tool[run_id] = {"t0": time.monotonic(), "name": name}

    def on_tool_end(self, output, *, run_id, **kw):
        st = self._tool.pop(run_id, None)
        if st is None:
            return
        self.writer.tool_call(
            turn_index=self.current_turn(),
            tool=st["name"],
            kind=_tool_kind(st["name"]),
            elapsed=round(time.monotonic() - st["t0"], 4),
        )
        self.tally_tools.append(st["name"])

    def on_tool_error(self, error, *, run_id, **kw):
        self._tool.pop(run_id, None)


def _role_for_node(node, model, role_for):
    """Decide the logical role of an LLM call.

    Node is the reliable signal: the orchestrator runs in the "agent" node, while the
    evaluator swarm runs inside the evaluate_answer tool (the "tools" node). When both
    roles share one model id this is the only way to tell them apart. If node is
    missing (some backends omit it), fall back to the model-id mapping.
    """
    if node == "agent":
        return "orchestrator"
    if node == "tools":
        return "evaluator"
    return role_for(model)


# Tool name to category, so the analysis can isolate retrieval latency.
_MCP_TOOLS = {"get_problem", "list_problem_solutions", "get_problem_solution",
              "search_problems"}
_FLOW_TOOLS = {"list_questions", "start_question", "review_coverage", "end_interview"}


def _tool_kind(name: str) -> str:
    if name in _MCP_TOOLS:
        return "mcp"
    if name == "web_search":
        return "web"
    if name == "evaluate_answer":
        return "eval"
    if name in _FLOW_TOOLS:
        return "flow"
    return "other"
