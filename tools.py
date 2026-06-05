"""Interview-flow tools — the agent's action surface.

These let the orchestrator run the session itself (the candidate no longer
controls flow). Flow/competency tools mutate the graph's custom state by
returning a `Command(update=...)`; each must answer its tool call with a
`ToolMessage` (Bedrock requires every tool_use to get a tool_result).

`coverage` uses a dict-merge reducer in the state schema, so each
`track_competency` call returns only its delta.
"""
from typing import Annotated

from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from evaluators import evaluate_swarm
from questions import BANKS

# DuckDuckGo: no API key. max_results must be set on the wrapper (passing it to
# the tool is ignored). It's an unauthenticated scraper, so it can rate-limit —
# web_search() degrades gracefully so the agent can carry on.
_ddg = DuckDuckGoSearchResults(
    api_wrapper=DuckDuckGoSearchAPIWrapper(max_results=5, region="wt-wt", safesearch="moderate"),
    output_format="list",
)


def _bank(state: dict) -> list:
    return BANKS.get(state.get("modality", ""), [])


@tool
def list_questions(state: Annotated[dict, InjectedState]) -> str:
    """List the available questions for this round (index, title, difficulty).

    Use this to choose which question to ask next, adapting to how the candidate
    has performed so far.
    """
    bank = _bank(state)
    if not bank:
        return "No questions available for this round."
    cur = state.get("question_index", -1)
    header = (
        f"Current question index: {cur}.\n" if cur is not None and cur >= 0
        else "No question has been posed yet.\n"
    )
    listing = "\n".join(
        f"  {i}: {q['title']} ({q['difficulty']}) [slug: {q['id']}]" for i, q in enumerate(bank)
    )
    return header + "Available questions:\n" + listing


@tool
def start_question(
    index: int,
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState],
) -> Command:
    """Set the current question to `index` and get its full prompt to pose.

    Choose `index` adaptively: if the candidate did well, go harder; if they
    struggled, keep it comparable or revisit fundamentals.
    """
    bank = _bank(state)
    if not 0 <= index < len(bank):
        return Command(update={"messages": [ToolMessage(
            f"Invalid index {index}; valid range is 0-{len(bank) - 1}.",
            tool_call_id=tool_call_id,
        )]})
    q = bank[index]
    return Command(update={
        "question_index": index,
        "asked": [index],  # appended via the state reducer
        "messages": [ToolMessage(
            f"Now on question {index} — {q['title']} ({q['difficulty']}) "
            f"[LeetCode slug: {q['id']}]:\n{q['prompt']}",
            tool_call_id=tool_call_id,
        )],
    })


@tool
async def evaluate_answer(
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Run the parallel evaluator swarm on the candidate's most recent answer.

    Fans out four sub-agents (one per dimension for this round) that each score the
    answer 1-5 with strengths and gaps. Call this after a substantive answer, then
    use the results to give focused feedback and decide whether to follow up or move on.
    """
    bank = _bank(state)
    qi = state.get("question_index", -1)
    question = bank[qi]["prompt"] if isinstance(qi, int) and 0 <= qi < len(bank) else ""

    # Evaluate the WHOLE exchange on the current question: everything since it was
    # posed (the candidate's answer plus how they handled the follow-ups).
    msgs = state.get("messages", [])
    start = 0
    for i in range(len(msgs) - 1, -1, -1):
        if isinstance(msgs[i], ToolMessage) and str(getattr(msgs[i], "content", "")).startswith(
            "Now on question"
        ):
            start = i + 1
            break
    lines = []
    for m in msgs[start:]:
        if isinstance(m, HumanMessage):
            c = m.content if isinstance(m.content, str) else str(m.content)
            lines.append(f"Candidate: {c}")
        elif isinstance(m, AIMessage):
            t = m.content if isinstance(m.content, str) else "".join(
                b.get("text", "") for b in m.content if isinstance(b, dict))
            if t.strip():
                lines.append(f"Interviewer: {t}")
    discussion = "\n".join(lines).strip()
    if not discussion:
        return Command(update={"messages": [ToolMessage(
            "No candidate answer to evaluate yet.", tool_call_id=tool_call_id)]})

    try:
        from langgraph.config import get_stream_writer
        writer = get_stream_writer()
    except Exception:  # not in a streaming context (e.g. offline tests)
        writer = None
    results, total = await evaluate_swarm(
        question, discussion,
        state.get("role", ""), state.get("company", ""), state.get("modality", ""),
        writer=writer,
    )
    # Store plain dicts in state (Pydantic objects don't serialize cleanly in checkpoints).
    results_ser, lines, coverage = [], [], {}
    for r in results:
        a = r["assessment"]
        results_ser.append({
            "dimension": r["dimension"],
            "assessment": a.model_dump() if a else None,
            "elapsed": r["elapsed"],
        })
        if a is None:
            lines.append(f"{r['dimension']}: (evaluation failed)")
            continue
        lines.append(f"{r['dimension']}: {a.score}/5 — {a.verdict}")
        coverage[r["dimension"]] = f"{a.score}/5"
    summary = "Evaluator swarm results:\n" + "\n".join(lines)
    return Command(update={
        "evaluations": {"results": results_ser, "total": total},
        "coverage": coverage,  # merged via the state reducer; feeds the sidebar
        "messages": [ToolMessage(summary, tool_call_id=tool_call_id)],
    })


@tool
def review_coverage(state: Annotated[dict, InjectedState]) -> str:
    """Review which competency areas you've assessed so far and their status."""
    cov = state.get("coverage") or {}
    if not cov:
        return "No competencies assessed yet."
    return "Coverage so far:\n" + "\n".join(f"  - {k}: {v}" for k, v in cov.items())


@tool
def end_interview(
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """End the round once you've covered enough; then give a brief closing summary."""
    return Command(update={
        "ended": True,
        "messages": [ToolMessage(
            "Interview ended. Give a brief closing summary now.", tool_call_id=tool_call_id,
        )],
    })


@tool
def web_search(query: str) -> str:
    """Search the web for real engineering references to ground or check a point.

    Most useful in system-design rounds — e.g. how a real system handles fan-out,
    or the trade-offs between two algorithms. Returns a few titles + snippets +
    links. Use sparingly, when it genuinely helps.
    """
    try:
        results = _ddg.invoke(query)
    except Exception as e:  # rate limit / network — don't break the interview
        return f"Web search unavailable right now ({type(e).__name__}); proceed without it."
    if not results:
        return "No results found."
    lines = [
        f"- {r.get('title', '')}: {r.get('snippet', '')} ({r.get('link', '')})"
        for r in (results if isinstance(results, list) else [])[:5]
    ]
    return "Search results:\n" + "\n".join(lines)


TOOLS = [
    list_questions, start_question, evaluate_answer, review_coverage,
    end_interview, web_search,
]
