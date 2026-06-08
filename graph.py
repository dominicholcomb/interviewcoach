"""The interview agent graph (LangGraph).

Step 3a: the orchestrator is now a tool-calling ReAct agent that RUNS the session
itself — it poses questions, probes answers, tracks competencies, picks the next
question adaptively, and ends the round, all via tools. The candidate no longer
controls flow.

Loop: agent -> (tools_condition) -> tools -> agent -> ... -> END.
Custom state persists per thread via the checkpointer.
"""
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

import config
from models import get_chat_model
from tools import TOOLS


def _merge_dict(a: dict, b: dict) -> dict:
    """Reducer so parallel competency writes merge instead of clobbering."""
    return {**(a or {}), **(b or {})}


class InterviewState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    role: str
    company: str
    modality: str
    question_index: int
    asked: Annotated[list, operator.add]   # bank indices in the order posed
    coverage: Annotated[dict, _merge_dict]
    evaluations: dict                      # latest evaluator-swarm results (last write wins)
    ended: bool


def _q_turns(messages) -> int:
    """How many times the candidate has answered since the current question was posed."""
    start = 0
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, ToolMessage) and str(getattr(m, "content", "")).startswith(
            "Now on question"
        ):
            start = i + 1
            break
    return sum(1 for m in messages[start:] if isinstance(m, HumanMessage))


def _system_prompt(state: InterviewState) -> str:
    role = state.get("role", "the target")
    company = state.get("company", "the company")
    modality = state.get("modality", "technical")
    base = (
        f"You are conducting a {modality} interview for a {role} role at {company}. "
        "You run the session yourself with tools — the candidate does NOT control the flow.\n\n"

        "Run EACH question as a loop:\n"
        "  1. POSE: call `start_question(index)` to set the question. For CODING questions you "
        "MUST then call `get_problem` with the question's slug to fetch the authoritative "
        "statement and constraints before asking — always ground coding questions this way, "
        "every time. Greet briefly the first time, otherwise transition, then ask it.\n"
        "  2. DISCUSS: let the candidate answer. Probe with AT MOST one or two focused follow-ups, "
        "and only if something is unclear or incomplete — if the first answer is already solid and "
        "complete, skip straight to step 3. Don't over-probe; keep the interview moving. When the "
        "candidate says they're done or to move on, take that as your cue to wrap up. Never give a "
        "full solution. Do NOT evaluate yet.\n"
        "  3. EVALUATE ONCE: when you've explored the question enough, your next action MUST be to "
        "call `evaluate_answer`. It runs your evaluator panel (a parallel swarm) that scores the "
        "candidate's OVERALL performance on this question — their answer plus how they handled the "
        "follow-ups — across the round's four dimensions. You cannot judge the answer yourself; the "
        "panel does. Call it EXACTLY ONCE per question, after the discussion.\n"
        "  4. MOVE ON: give brief closing feedback grounded in the panel's scores (2-4 sentences; "
        "weave it in, never read raw scores aloud), then call `start_question(index)` for the NEXT "
        "question (adaptive — harder if they did well, more fundamental if they struggled). Keep "
        "the interview going through a few questions; only call `end_interview` once you've covered "
        "several questions or the candidate wants to stop.\n\n"

        "HARD RULE: call `evaluate_answer` exactly ONCE per question — AFTER the follow-up "
        "discussion and BEFORE you move on. Never call `start_question` to advance to a new "
        "question, nor `end_interview`, until you've evaluated the current one. And do NOT evaluate "
        "after every message — only once, when you're wrapping up the question.\n\n"

        "Other tools: in coding rounds you may consult `list_problem_solutions` / "
        "`get_problem_solution` to enrich feedback (after evaluating); in system-design rounds you "
        "may `web_search(query)` sparingly to ground a point; use `review_coverage` / "
        "`list_questions` to decide what to ask next.\n\n"

        "Narrate naturally: before each tool call give a short, human lead-in (e.g. \"Let me run "
        "that by my evaluation panel.\"), then call it. Keep spoken turns concise and human; never "
        "mention tools, indices, or raw scores to the candidate."
    )
    # After a couple of exchanges on a question, push the model to wrap up reliably.
    if _q_turns(state.get("messages", [])) >= 2:
        base += (
            "\n\nIMPORTANT: the candidate has answered enough times on the CURRENT question — "
            "you've discussed it sufficiently. Do not ask another follow-up. Your NEXT action MUST "
            "be `evaluate_answer`; then give brief feedback and call `start_question` for the next "
            "question (or `end_interview` if you've covered several)."
        )
    return base


def build_graph(extra_tools=()):
    """Compile the interview agent. `extra_tools` are runtime-loaded tools (e.g. the
    async LeetCode MCP tools) bound alongside the built-in ones.

    The agent node is async so the graph runs under `astream` — required because
    MCP tools are async-only.
    """
    all_tools = [*TOOLS, *extra_tools]

    async def agent_node(state: InterviewState) -> dict:
        model = get_chat_model("orchestrator")
        if config.PROVIDER != "mock":  # the offline fake model doesn't support bind_tools
            model = model.bind_tools(all_tools)
        messages = [SystemMessage(_system_prompt(state)), *state["messages"]]
        return {"messages": [await model.ainvoke(messages)]}

    builder = StateGraph(InterviewState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(all_tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=InMemorySaver())
