"""validate_vllm.py: the gate that proves Qwen3 on vLLM can do what the app needs.

Run this against a live vLLM server before any benchmark run. It exercises the two
risky capabilities the graph depends on, reusing the app's own model factory
(models.get_chat_model) so it tests the real code path, not a toy:

  (A) tool-calling round-trip: the orchestrator binds tools and must emit a valid
      tool call. Depends on the server's --enable-auto-tool-choice + --tool-call-parser.
  (B) structured output: the evaluator must return a schema-valid DimensionAssessment.
      On vLLM this uses guided JSON (models.structured_method).

Usage (point .env at the vLLM server first, LLM_PROVIDER=vllm):
    python validate_vllm.py
    python validate_vllm.py --skip-tools      # only test structured output

Exit code 0 = both pass (or the one you ran). Non-zero = a capability failed; the
message says what server flag to change (parser swap, or evaluator json_mode).
"""
import argparse
import asyncio
import sys

import config


def _banner(msg):
    print("\n" + "=" * 64 + f"\n  {msg}\n" + "=" * 64)


async def test_tool_calling() -> bool:
    """(A) Bind a trivial tool and confirm the orchestrator emits a tool call."""
    from langchain_core.tools import tool
    from langchain_core.messages import HumanMessage
    from models import get_chat_model

    @tool
    def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        return f"sunny in {city}"

    model = get_chat_model("orchestrator").bind_tools([get_weather])
    print("  invoking orchestrator with a tool that should be called…")
    resp = await model.ainvoke(
        [HumanMessage("What's the weather in Seattle? Use the tool.")]
    )
    tcs = getattr(resp, "tool_calls", None) or []
    if tcs and tcs[0].get("name") == "get_weather":
        print(f"  PASS: model called {tcs[0]['name']}({tcs[0].get('args')})")
        return True
    print("  FAIL: no valid tool call emitted.")
    print(f"    response content: {str(resp.content)[:200]!r}")
    print(f"    tool_calls: {tcs}")
    print("    FIX: restart vLLM with --enable-auto-tool-choice and try a different")
    print("         --tool-call-parser (hermes -> qwen for Qwen3 models).")
    return False


async def test_structured_output() -> bool:
    """(B) Confirm the evaluator returns a schema-valid DimensionAssessment."""
    from evaluators import DimensionAssessment
    from models import get_chat_model, structured_method
    from langchain_core.messages import HumanMessage, SystemMessage

    method = structured_method("evaluator")
    print(f"  structured-output method for this backend: {method or '(default)'}")
    base = get_chat_model("evaluator")
    model = (base.with_structured_output(DimensionAssessment, method=method) if method
             else base.with_structured_output(DimensionAssessment))
    print("  invoking evaluator for a 1-dimension rubric score…")
    out = await model.ainvoke([
        SystemMessage("You score ONE dimension of an interview answer, 1-5, with a "
                      "one-line verdict, strengths, and gaps. Respond via the schema."),
        HumanMessage("Question: reverse a linked list. Answer: 'iterate, repoint "
                     "next pointers, track prev; O(n) time O(1) space.' Score the "
                     "'correctness' dimension."),
    ])
    if isinstance(out, DimensionAssessment) and 1 <= out.score <= 5:
        print(f"  PASS: score={out.score}/5, verdict={out.verdict!r}")
        return True
    print(f"  FAIL: unexpected output: {out!r}")
    print("    FIX: if json_schema is unsupported by the served model, switch")
    print("         models.structured_method() to return 'json_mode' and add an")
    print("         explicit JSON instruction to the evaluator system prompt.")
    return False


async def amain(args) -> int:
    _banner("M1 vLLM validation")
    print(f"  provider        : {config.PROVIDER}")
    print(f"  orchestrator    : {config.ORCHESTRATOR_MODEL}")
    print(f"  evaluator       : {config.EVALUATOR_MODEL}")
    if config.PROVIDER == "vllm":
        print(f"  orchestrator URL: {config.VLLM_ORCHESTRATOR_URL}")
        print(f"  evaluator URL   : {config.VLLM_EVALUATOR_URL}")
    elif config.PROVIDER == "mock":
        print("  NOTE: PROVIDER=mock cannot validate tool calling / structured "
              "output.\n        Set LLM_PROVIDER=vllm (or bedrock) to run a real check.")

    results = {}
    if not args.skip_tools:
        _banner("(A) tool-calling round-trip")
        try:
            results["tool_calling"] = await test_tool_calling()
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            results["tool_calling"] = False
    if not args.skip_structured:
        _banner("(B) structured output")
        try:
            results["structured_output"] = await test_structured_output()
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            results["structured_output"] = False

    _banner("RESULT")
    for k, v in results.items():
        print(f"  {k:<20} {'PASS' if v else 'FAIL'}")
    ok = all(results.values()) and results
    print("\n  " + ("ALL CHECKS PASSED. Cleared for benchmark runs."
                     if ok else "NOT READY. Fix the FAILs above before running experiments."))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="Validate vLLM tool-calling + structured output")
    ap.add_argument("--skip-tools", action="store_true", help="skip the tool-calling test")
    ap.add_argument("--skip-structured", action="store_true", help="skip the structured-output test")
    args = ap.parse_args()
    sys.exit(asyncio.run(amain(args)))


if __name__ == "__main__":
    main()
