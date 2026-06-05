"""Central configuration for InterviewCoach.

Everything the agent app needs to reach an LLM lives here, behind a single
provider switch. During development we point at AWS Bedrock (Claude Sonnet as
the orchestrator, Claude Haiku as the evaluators); later we flip LLM_PROVIDER
to "vllm" and swap the model ids — no app code changes.

Why two client "kinds": Claude on Bedrock is NOT OpenAI-compatible — best
practice is the native AnthropicBedrock client (Messages API). vLLM, our final
deployment target, IS OpenAI-compatible. The chat()/stream_chat() layer in
llm.py hides that difference so the rest of the app never sees it.
"""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class LLMSpec:
    """Everything needed to make one chat/messages call.

    kind selects how the client is built and called:
      "bedrock" — AnthropicBedrock (Claude via AWS Bedrock; Messages API)
      "openai"  — plain OpenAI client at `endpoint` (vLLM, OpenAI-compatible)
      "mock"    — no network; canned responses for offline dev
    """
    kind: str
    model: str                 # Bedrock model/inference-profile id, or vLLM model id
    endpoint: str | None = None    # vLLM base_url
    api_key: str | None = None     # vLLM api key
    region: str | None = None      # Bedrock AWS region
    max_tokens: int = 1024


def _env(key: str, default: str | None = None) -> str | None:
    return os.getenv(key, default)


# Which backend the whole app uses right now: bedrock | vllm | mock
PROVIDER = _env("LLM_PROVIDER", "bedrock")

# --- AWS Bedrock (dev backend: Claude Sonnet + Haiku) ---
# AnthropicBedrock reads the standard AWS credential chain. It defaults the
# region to us-east-1 and does NOT read ~/.aws/config, so we pass it explicitly.
AWS_REGION = _env("AWS_REGION", "us-east-1")

# --- vLLM on TPU (used later) ---
# One model per vLLM server, so each role can point at its own port/host.
VLLM_BASE_URL = _env("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_ORCHESTRATOR_URL = _env("VLLM_ORCHESTRATOR_URL", VLLM_BASE_URL)
VLLM_EVALUATOR_URL = _env("VLLM_EVALUATOR_URL", VLLM_BASE_URL)
VLLM_API_KEY = _env("VLLM_API_KEY", "EMPTY")

# Per-role model ids. On Bedrock these are inference-profile ids (the bare
# `anthropic.claude-...` id 400s in most regions — use a global/us/eu profile).
# With vLLM they become the served model ids (Qwen3-30B, Mistral Small 3.1).
ORCHESTRATOR_MODEL = _env("ORCHESTRATOR_MODEL", "global.anthropic.claude-sonnet-4-6")
EVALUATOR_MODEL = _env("EVALUATOR_MODEL", "global.anthropic.claude-haiku-4-5-20251001-v1:0")

# Required by the Anthropic Messages API; sensible default for short replies.
MAX_TOKENS = int(_env("LLM_MAX_TOKENS", "1024"))


def spec_for(role: str) -> LLMSpec:
    """Resolve the LLM spec for a logical role ("orchestrator" | "evaluator")."""
    model = ORCHESTRATOR_MODEL if role == "orchestrator" else EVALUATOR_MODEL
    if PROVIDER == "bedrock":
        return LLMSpec("bedrock", model, region=AWS_REGION, max_tokens=MAX_TOKENS)
    if PROVIDER == "vllm":
        url = VLLM_ORCHESTRATOR_URL if role == "orchestrator" else VLLM_EVALUATOR_URL
        return LLMSpec("openai", model, endpoint=url, api_key=VLLM_API_KEY, max_tokens=MAX_TOKENS)
    return LLMSpec("mock", model, max_tokens=MAX_TOKENS)
