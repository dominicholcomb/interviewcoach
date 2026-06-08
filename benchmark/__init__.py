"""Benchmark harness for InterviewCoach (Systems-for-ML characterization).

Modules:
  trace      TraceWriter: append-only JSONL records matching CONTRACT.md
  callbacks  BenchmarkCallback: LangChain handler capturing LLM/tool timing + tokens
  runner     headless scenario runner (no Streamlit) that replays interviews
  analysis   load JSONL traces, compute derived metrics, render plots
"""
