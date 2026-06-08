"""Evaluator swarm — rubric scoring of a candidate's answer.

Each evaluator is a focused, single-dimension assessment produced with structured
output (a Pydantic schema) by the *evaluator* model (Haiku). Step 4a wires a
single evaluator; 4b fans out the modality's four dimensions in parallel via
asyncio.gather; 4c synthesizes them.

Each call is timed so we can surface (and later profile) the parallel dispatch.
"""
import asyncio
import os
import time

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from models import get_chat_model, structured_method


class DimensionAssessment(BaseModel):
    """A single evaluator's rubric judgment of one dimension."""
    score: int = Field(..., ge=1, le=5, description="1-5 rubric score (5 = excellent)")
    verdict: str = Field(..., description="One-line verdict on this dimension")
    strengths: list[str] = Field(default_factory=list, description="What the candidate did well")
    gaps: list[str] = Field(default_factory=list, description="What was missing or weak")


# The four dimensions per modality (the proposal's evaluator swarms).
DIMENSIONS = {
    "coding": [
        ("correctness", "Does the approach correctly solve the problem (algorithm + reasoning)?"),
        ("complexity", "Are time/space complexity appropriate/optimal and correctly analyzed?"),
        ("edge cases", "Are edge cases and constraints identified and handled?"),
        ("communication", "Is the explanation clear, structured, and well-reasoned?"),
    ],
    "system design": [
        ("scalability", "Does the design scale to the load; are bottlenecks addressed?"),
        ("data modeling", "Are storage choices and data models appropriate and justified?"),
        ("failure modes", "Are reliability, consistency, and failure modes considered?"),
        ("trade-offs", "Are trade-offs surfaced and reasoned about explicitly?"),
    ],
}


def _messages(dimension, rubric, question, answer, role, company, modality):
    system = SystemMessage(
        f"You are a strict but fair interviewer evaluating ONE dimension of a candidate's overall "
        f"performance on a question in a {modality} interview for a {role} role at {company}.\n"
        f"Dimension: {dimension} — {rubric}\n"
        "Score 1-5 (5 = excellent, 1 = poor) based on the candidate's answer and how they handled "
        "the follow-up discussion. Judge the SUBSTANCE of the approach, not its verbosity — a "
        "correct, well-reasoned approach scores high even if briefly stated. Reserve low scores "
        "(1-2) for answers that are wrong, missing, or show real gaps on THIS dimension. Give a "
        "one-line verdict, the key strengths, and the key gaps for THIS dimension only."
    )
    human = HumanMessage(
        f"Question:\n{question}\n\nCandidate's answer and follow-up discussion:\n{answer}\n\n"
        f"Evaluate the '{dimension}' dimension based on the candidate's overall performance."
    )
    return [system, human]


async def evaluate_dimension(dimension, rubric, question, answer, role, company, modality) -> dict:
    """Run one evaluator. Returns {dimension, assessment|None, error|None, elapsed}."""
    # Structured output method depends on the backend (see models.structured_method).
    base = get_chat_model("evaluator")
    method = structured_method("evaluator")
    model = (
        base.with_structured_output(DimensionAssessment, method=method) if method
        else base.with_structured_output(DimensionAssessment)
    )
    t0 = time.monotonic()
    try:
        assessment = await model.ainvoke(
            _messages(dimension, rubric, question, answer, role, company, modality)
        )
        return {"dimension": dimension, "assessment": assessment, "error": None,
                "elapsed": time.monotonic() - t0}
    except Exception as e:  # structured-output can raise if the model emits no tool call
        return {"dimension": dimension, "assessment": None, "error": type(e).__name__,
                "elapsed": time.monotonic() - t0}


async def evaluate_first(question, answer, role, company, modality) -> list[dict]:
    """Step 4a: evaluate just the FIRST dimension for this modality."""
    dims = DIMENSIONS.get(modality, [])
    if not dims:
        return []
    name, rubric = dims[0]
    return [await evaluate_dimension(name, rubric, question, answer, role, company, modality)]


async def evaluate_swarm(question, answer, role, company, modality, writer=None):
    """Fan out all four dimensions in parallel. Returns (results, total_seconds).

    If a `writer` (LangGraph stream writer) is given, emit live progress so the UI
    can visualize the swarm: a 'start' event, a 'done' event per evaluator as it
    finishes (they complete at different times — that's the parallelism), and a
    final 'complete' event.
    """
    dims = DIMENSIONS.get(modality, [])
    if writer:
        writer({"phase": "start", "dimensions": [n for n, _ in dims]})
    t0 = time.monotonic()

    async def one(name, rubric):
        r = await evaluate_dimension(name, rubric, question, answer, role, company, modality)
        if writer:
            a = r["assessment"]
            writer({
                "phase": "done", "dimension": name,
                "assessment": a.model_dump() if a else None, "elapsed": r["elapsed"],
            })
        return r

    # A/B knob (benchmark): BENCH_EVAL_MODE=sequential awaits evaluators one at a
    # time to measure the parallel-dispatch speedup. Default is parallel (gather).
    if os.getenv("BENCH_EVAL_MODE") == "sequential":
        results = [await one(name, rubric) for name, rubric in dims]
    else:
        results = await asyncio.gather(*(one(name, rubric) for name, rubric in dims))
    total = time.monotonic() - t0
    if writer:
        writer({"phase": "complete", "total": total})
    return list(results), total
