"""InterviewCoach — Step 3a: the agent runs the session (with visible tool calls).

The orchestrator is a tool-calling agent: it poses questions, probes, tracks
competencies, picks the next question adaptively, and ends the round — all via
tools. Each tool call (and result) is shown inline in the chat so you can watch
the agent act. The sidebar is read-only progress from the agent's state.
"""
import asyncio
import threading
import uuid

import streamlit as st
from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage

import config
from graph import build_graph
from models import get_chat_model
from questions import BANKS

st.set_page_config(page_title="InterviewCoach", page_icon="🎤")


@st.cache_resource
def get_loop():
    """One persistent event loop on a daemon thread for the app's lifetime.

    The LeetCode MCP tools are async-only and bound to the loop they're created
    on, so the graph is BUILT and RUN on this single loop; sync Streamlit code
    bridges to it via run_coroutine_threadsafe.
    """
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


def run_sync(coro):
    return asyncio.run_coroutine_threadsafe(coro, get_loop()).result()


# Only these LeetCode MCP tools (all auth-free); skip user/submission ones.
_LEETCODE_TOOLS = {"get_problem", "list_problem_solutions", "get_problem_solution", "search_problems"}


@st.cache_resource
def get_graph():
    """Build the graph once, on the persistent loop, with MCP tools loaded."""
    async def build():
        extra = []
        if config.PROVIDER != "mock":
            try:
                from langchain_mcp_adapters.client import MultiServerMCPClient
                client = MultiServerMCPClient({"leetcode": {
                    "transport": "stdio", "command": "npx",
                    "args": ["-y", "@jinzcdev/leetcode-mcp-server", "--site", "global"],
                }})
                mcp_tools = await asyncio.wait_for(client.get_tools(), timeout=120)
                extra = [t for t in mcp_tools if t.name in _LEETCODE_TOOLS]
            except Exception as e:  # MCP unavailable → keep going without LeetCode grounding
                print("LeetCode MCP unavailable:", type(e).__name__, e)
                extra = []
        return build_graph(extra), [t.name for t in extra]

    return run_sync(build())


graph, mcp_tool_names = get_graph()


def _message_text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
    )


def _update_messages(update) -> list:
    """Messages from a node's `updates` payload — which is a dict, OR a list of
    dicts when the node emitted several updates in one step (parallel tool calls)."""
    items = update if isinstance(update, list) else [update]
    out = []
    for it in items:
        if isinstance(it, dict):
            out.extend(it.get("messages", []) or [])
    return out


def _fmt_call(tc: dict) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in (tc.get("args") or {}).items())
    name = tc["name"]
    if name in _LEETCODE_TOOLS:  # make MCP calls obviously identifiable
        return f"🟧 **LeetCode MCP** · `{name}({args})`"
    if name == "web_search":
        return f"🔎 **Web** · `{name}({args})`"
    return f"🔧 `{name}({args})`"


def _fmt_result(content) -> str:
    s = (content if isinstance(content, str) else str(content)).replace("\n", " ")
    return "↳ " + (s[:140] + ("…" if len(s) > 140 else ""))


def _render_tool_line(line: str):
    if line.startswith("↳"):  # tool result
        st.caption(line)
    else:  # tool call (🔧 internal, or 🟧 LeetCode MCP)
        st.markdown(line)


def reset_session():
    for k in ["setup", "thread_id", "history", "role", "company", "modality", "pending_pose"]:
        st.session_state.pop(k, None)


# ---------------------------------------------------------------- setup screen
if "setup" not in st.session_state:
    st.title("InterviewCoach")
    st.caption(f"Step 3a · agent-driven interview · provider=`{config.PROVIDER}`")
    with st.form("setup_form"):
        role = st.text_input("Target role", "Backend Engineer")
        company = st.text_input("Target company", "Netflix")
        modality = st.selectbox("Round type", list(BANKS.keys()))
        started = st.form_submit_button("Start interview", type="primary")
    if started:
        st.session_state.setup = True
        st.session_state.role = role.strip() or "Software Engineer"
        st.session_state.company = company.strip() or "a top tech company"
        st.session_state.modality = modality
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []          # [{role, text, tools?}]
        st.session_state.pending_pose = True
        st.rerun()
    st.stop()

# ---------------------------------------------------------------- interview UI
cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
bank = BANKS[st.session_state.modality]


def agent_state() -> dict:
    try:
        return run_sync(graph.aget_state(cfg)).values
    except Exception:
        return {}


with st.sidebar:
    st.markdown(f"**Role:** {st.session_state.role}")
    st.markdown(f"**Company:** {st.session_state.company}")
    st.markdown(f"**Round:** {st.session_state.modality}")
    st.divider()
    snap = agent_state()
    qi = snap.get("question_index", -1)
    asked = snap.get("asked") or []
    on_question = isinstance(qi, int) and 0 <= qi < len(bank)
    if on_question:
        st.markdown(f"**{bank[qi]['title']}** · {bank[qi]['difficulty']}")
        st.caption(f"Question {len(asked)} of up to {len(bank)} · index {qi}")
    if snap.get("ended"):
        st.success("Interview complete")
    elif not on_question:
        st.caption("Warming up…")
    coverage = snap.get("coverage") or {}
    if coverage:
        st.divider()
        st.markdown("**Competencies assessed**")
        for area, status in coverage.items():
            st.caption(f"• {area}: {status}")
    st.divider()
    st.caption("🔌 LeetCode grounding: " + ("on" if mcp_tool_names else "off"))
    sample_clicked = st.button(
        "💡 Sample answer",
        use_container_width=True,
        help="Draft a strong example answer to where the conversation is now, and submit it.",
    )
    if st.button("Restart", use_container_width=True):
        reset_session()
        st.rerun()

st.title("InterviewCoach")


def stream_items(state_update: dict):
    """Bridge the async graph stream to a sync generator for Streamlit."""
    async def agen():
        async for item in graph.astream(
            state_update, config=cfg, stream_mode=["updates", "messages", "custom"]
        ):
            yield item

    gen = agen()
    loop = get_loop()
    while True:
        try:
            yield asyncio.run_coroutine_threadsafe(gen.__anext__(), loop).result()
        except StopAsyncIteration:
            break


def run_agent(state_update: dict):
    """Stream the agent turn, interleaving narration text with tool calls in order.

    Each text run becomes its own block; a tool call/result closes the current
    text block and renders a chip, so subsequent narration appears below it —
    reproducing the natural "say something → call tool → say more" flow.
    """
    segments: list = []        # ("text", str) | ("tool", line) | ("eval", dict)
    called: list[str] = []     # tool names the agent invoked this turn
    acc = ""
    text_box = None
    eval_data = None
    swarm_box = None
    swarm_dims: list[str] = []
    swarm_results: list[dict] = []

    def close_text():
        nonlocal acc, text_box
        if acc:
            segments.append(("text", acc))
        acc = ""
        text_box = None

    def draw_swarm(final=False, total=None):
        done = {r["dimension"]: r for r in swarm_results}
        with swarm_box.container():
            if final:
                render_eval({"results": swarm_results, "total": total})
                return
            st.caption("🧪 Evaluator swarm — 4 sub-agents scoring in parallel…")
            for name in swarm_dims:
                r = done.get(name)
                if r and r.get("assessment"):
                    st.markdown(f"✓ **{name}** · {r['assessment']['score']}/5 · "
                                f"{r['elapsed'] * 1000:.0f} ms")
                elif r:
                    st.markdown(f"✓ **{name}** · (failed)")
                else:
                    st.markdown(f"⏳ {name}…")

    with st.chat_message("assistant"):
        for mode, payload in stream_items(state_update):
            if mode == "updates":
                lines: list[str] = []
                if payload.get("agent") is not None:
                    for m in _update_messages(payload["agent"]):
                        for tc in (getattr(m, "tool_calls", None) or []):
                            called.append(tc["name"])
                            lines.append(_fmt_call(tc))
                if payload.get("tools") is not None:
                    for m in _update_messages(payload["tools"]):
                        content = getattr(m, "content", "")
                        if str(content).startswith("Evaluator swarm results:"):
                            continue  # shown as the 📊 panel instead of a ↳ line
                        lines.append(_fmt_result(content))
                for line in lines:
                    close_text()  # finish any open narration block before the chip
                    segments.append(("tool", line))
                    _render_tool_line(line)
            elif mode == "custom":  # live evaluator-swarm progress
                phase = payload.get("phase")
                if phase == "start":
                    close_text()
                    swarm_dims = payload.get("dimensions", [])
                    swarm_results = []
                    swarm_box = st.empty()
                    draw_swarm()
                elif phase == "done" and swarm_box is not None:
                    swarm_results.append({
                        "dimension": payload["dimension"],
                        "assessment": payload.get("assessment"),
                        "elapsed": payload["elapsed"],
                    })
                    draw_swarm()
                elif phase == "complete" and swarm_box is not None:
                    eval_data = {"results": swarm_results, "total": payload.get("total")}
                    draw_swarm(final=True, total=payload.get("total"))
                    segments.append(("eval", eval_data))
            else:  # "messages" — stream the agent's text (incl. pre-tool narration)
                chunk, meta = payload
                if meta.get("langgraph_node") != "agent":
                    continue
                if not isinstance(chunk, AIMessageChunk):
                    continue
                text = _message_text(chunk.content)
                if text:
                    acc += text
                    if text_box is None:
                        text_box = st.empty()
                    text_box.markdown(acc)
        close_text()

        # Fallback: if custom events didn't arrive but the swarm ran, pull from state.
        if eval_data is None and "evaluate_answer" in called:
            eval_data = agent_state().get("evaluations")
            if eval_data:
                render_eval(eval_data)
                segments.append(("eval", eval_data))

    if segments:
        st.session_state.history.append({"role": "assistant", "segments": segments})


def _entry_text(entry: dict) -> str:
    if entry["role"] == "user":
        return entry.get("text", "")
    return " ".join(c for kind, c in entry.get("segments", []) if kind == "text")


def generate_sample_answer() -> str:
    """Draft a strong candidate reply to the whole conversation so far."""
    model = get_chat_model("orchestrator")  # no tools — just a candidate persona
    transcript = "\n\n".join(
        f"{'Interviewer' if e['role'] == 'assistant' else 'Candidate'}: {_entry_text(e)}"
        for e in st.session_state.history
        if _entry_text(e).strip()
    )
    system = SystemMessage(
        f"You are a strong candidate in a {st.session_state.modality} interview for a "
        f"{st.session_state.role} role at {st.session_state.company}. Given the interview "
        "conversation so far, write ONLY your next reply as the candidate — responding to "
        "the interviewer's most recent message and taking the whole conversation into "
        "account. Be concise and impressive; answer directly without restating the question."
    )
    human = HumanMessage(
        f"Interview conversation so far:\n\n{transcript}\n\nYour next reply as the candidate:"
    )
    return _message_text(model.invoke([system, human]).content)


def render_eval(eval_data: dict):
    """Render the rubric panel from the evaluator swarm's results."""
    results = (eval_data or {}).get("results") or []
    if not results:
        return
    total = eval_data.get("total")
    label = "📊 Evaluation" + (f" · swarm {total * 1000:.0f} ms" if total else "")
    with st.expander(label, expanded=True):
        for e in results:
            a = e.get("assessment")  # plain dict or None
            dim = e["dimension"]
            if not a:
                st.caption(f"{dim}: evaluation unavailable")
                continue
            c1, c2 = st.columns([1, 4])
            c1.metric(dim, f"{a['score']}/5")
            with c2:
                st.markdown(f"*{a['verdict']}*")
                if a.get("strengths"):
                    st.markdown("**Strengths:** " + "; ".join(a["strengths"]))
                if a.get("gaps"):
                    st.markdown("**Gaps:** " + "; ".join(a["gaps"]))
            st.caption(f"⏱ {e['elapsed'] * 1000:.0f} ms")


def submit_answer(text: str):
    st.session_state.history.append({"role": "user", "text": text})
    with st.chat_message("user"):
        st.markdown(text)
    run_agent({"messages": [("user", text)]})


# Replay transcript so far (interleaved narration + tool calls).
for entry in st.session_state.history:
    with st.chat_message(entry["role"]):
        if entry["role"] == "user":
            st.markdown(entry["text"])
        else:
            for kind, content in entry.get("segments", []):
                if kind == "text":
                    st.markdown(content)
                elif kind == "eval":
                    render_eval(content)
                else:
                    _render_tool_line(content)

# Kick the agent off once: it picks and poses the first question.
if st.session_state.pop("pending_pose", False):
    run_agent({
        "messages": [("user", "Please begin the interview.")],  # hidden control turn
        "role": st.session_state.role,
        "company": st.session_state.company,
        "modality": st.session_state.modality,
        "question_index": -1,
        "asked": [],
        "coverage": {},
        "ended": False,
    })
    st.rerun()

answer = st.chat_input("Your answer…")

if sample_clicked:
    with st.spinner("Drafting a sample answer…"):
        sample = generate_sample_answer()
    submit_answer(sample)
    st.rerun()
elif answer:
    submit_answer(answer)
    st.rerun()
