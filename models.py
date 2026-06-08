"""Model factory — the one place we build an LLM client.

`get_chat_model(role)` returns a LangChain chat model for a logical role
("orchestrator" | "evaluator"), chosen by the provider switch in config.py:

  bedrock -> ChatBedrockConverse (Claude on AWS Bedrock; dev backend)
  vllm    -> ChatOpenAI pointed at the vLLM server (final backend)
  mock    -> GenericFakeChatModel (offline, no network)

Both real backends are LangChain BaseChatModels with the SAME interface, so the
graph and (later) tool-calling never know which backend is live — swapping
Bedrock -> vLLM is a config change, not a code change.
"""
from functools import lru_cache

import config


def structured_method(role: str) -> str | None:
    """Return the `method=` to pass to `.with_structured_output(...)`, per backend.

    vllm uses "json_schema" (guided decoding), which is more reliable than
    function-calling-based structured output and avoids depending on the tool-call
    parser. bedrock and mock use the LangChain default (None). If a served model
    rejects json_schema, fall back to "json_mode".
    """
    return "json_schema" if config.PROVIDER == "vllm" else None


def _endless_mock(role: str):
    """An infinite stream of canned AIMessages so the mock survives many turns."""
    from langchain_core.messages import AIMessage
    while True:
        yield AIMessage(content=f"[mock:{role}] (LangGraph orchestrator reply)")


@lru_cache(maxsize=None)
def get_chat_model(role: str):
    """Build (once per role) and return the LangChain chat model for that role."""
    spec = config.spec_for(role)

    if spec.kind == "bedrock":
        # ChatBedrockConverse auto-detects AWS_BEARER_TOKEN_BEDROCK from the env
        # (its bedrock_api_key field defaults to that var) and builds its own
        # bedrock-runtime client honoring the bearer token.
        from langchain_aws import ChatBedrockConverse
        return ChatBedrockConverse(
            model=spec.model,
            region_name=spec.region,
            max_tokens=spec.max_tokens,
            temperature=0,
        )

    if spec.kind == "openai":  # vLLM, OpenAI-compatible
        from langchain_openai import ChatOpenAI
        # streaming=True so the benchmark callback's on_llm_new_token fires and we
        # can measure TTFT (prefill proxy). stream_usage=True keeps token counts
        # flowing in streaming mode, where they're otherwise dropped.
        return ChatOpenAI(
            model=spec.model,
            base_url=spec.endpoint,
            api_key=spec.api_key,
            max_tokens=spec.max_tokens,
            temperature=0,
            streaming=True,
            stream_usage=True,
        )

    # mock
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    return GenericFakeChatModel(messages=_endless_mock(role))
