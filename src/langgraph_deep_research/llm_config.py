"""Configuration for the LLM used in the research agents.

Two backends, tried in order:

- kilo: OpenAI-compatible gateway (default primary; the Gemini free tier is
  easily exhausted at 500 requests/day).
- Gemini: Google AI Studio.

The order is controlled by ``PRIMARY_LLM`` (``kilo`` or ``gemini``). The other
backend is used as a single automatic fallback, so a quota/rate-limit failure
on the primary doesn't kill the research run. The failing call is logged with
the underlying error before the fallback is tried. Both use max_retries=0 so
errors surface immediately instead of stalling behind retry backoff.

Gemini returns ``content`` as a list of text parts (e.g. ``[{type: text,
text: ...}]``) while every consumer in this codebase expects a ``str``.
Responses are normalized to a plain string at this module boundary and the
kilo fallback is normalized the same way for a consistent contract.
"""

import logging
import os
import time

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from .config import config

_log = logging.getLogger(__name__)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
PRIMARY_LLM = os.getenv("PRIMARY_LLM", "kilo").lower()

# Opt-in; only reasoning models (o-series, gpt-5, DeepSeek-R1-style) accept
# this.
KILO_REASONING_EFFORT = os.getenv("KILO_REASONING_EFFORT")

_kilo_kwargs = (
    {"reasoning_effort": KILO_REASONING_EFFORT} if KILO_REASONING_EFFORT else {}
)


class KiloChatOpenAI(ChatOpenAI):
    """Surfaces the kilo gateway's ``reasoning`` stream deltas.

    langchain-openai drops ``reasoning``/``reasoning_content`` chat-completion
    deltas entirely, so thinking traces never reach callbacks. Lift them into
    additional_kwargs, where api._chunk_parts already looks.
    """

    def _convert_chunk_to_generation_chunk(
        self, chunk, default_chunk_class, base_generation_info
    ):
        generation_chunk = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if generation_chunk is None:
            return None
        choices = chunk.get("choices") or []
        delta = (choices[0].get("delta") or {}) if choices else {}
        reasoning = delta.get("reasoning") or delta.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            message = generation_chunk.message
            previous = message.additional_kwargs.get("reasoning_content", "")
            message.additional_kwargs = {
                **message.additional_kwargs,
                "reasoning_content": previous + reasoning,
            }
        return generation_chunk


_kilo = KiloChatOpenAI(
    model=config.KILO_MODEL,
    api_key=config.KILO_API_KEY,
    base_url=config.KILO_BASE_URL,
    max_retries=0,
    **_kilo_kwargs,
)

_gemini = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=config.GOOGLE_API_KEY,
    max_retries=0,
    # _normalized drops thought blocks on non-streaming paths, keeping the
    # str-content contract.
    include_thoughts=True,
)


def configured_llm_backends() -> list[str]:
    """Return configured providers without exposing credentials."""
    backends = []
    if config.KILO_API_KEY:
        backends.append("kilo")
    if config.GOOGLE_API_KEY:
        backends.append("gemini")
    return backends


def _text_content(message: AIMessage) -> str:
    """Flatten an AIMessage's content to a string.

    OpenAI-style backends return a plain string. Gemini returns a list of
    dicts like [{type: text, text: ...}]; text parts are joined in order.
    """
    content = message.content
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        return "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    return str(content)


def _normalized(message: AIMessage) -> AIMessage:
    """Return a copy of ``message`` whose content is a plain string."""
    if isinstance(message.content, str):
        return message
    return AIMessage(
        content=_text_content(message),
        additional_kwargs=message.additional_kwargs,
        response_metadata=message.response_metadata,
        id=message.id,
        tool_calls=message.tool_calls,
        usage_metadata=message.usage_metadata,
    )


def _make_chain(primary, fallback):
    """Return a runnable with a temporary, sticky provider fallback."""

    primary_disabled_until = 0.0

    def _is_rate_limited(exc: Exception) -> bool:
        response = getattr(exc, "response", None)
        status = getattr(exc, "status_code", None) or getattr(
            response, "status_code", None
        )
        text = str(exc).lower()
        return (
            status == 429
            or "rate limit" in text
            or "quota" in text
            or "too many requests" in text
        )

    def _try_primary(messages):
        nonlocal primary_disabled_until
        if time.monotonic() < primary_disabled_until:
            return _normalized(fallback.invoke(messages))
        try:
            return _normalized(primary.invoke(messages))
        except Exception as exc:  # noqa: BLE001
            if _is_rate_limited(exc):
                primary_disabled_until = time.monotonic() + 60
            _log.warning(
                "%s call failed (max_retries=0); switching to %s for this run: %s",
                primary.__class__.__name__,
                fallback.__class__.__name__,
                exc,
            )
            return _normalized(fallback.invoke(messages))

    return RunnableLambda(_try_primary)


def _chain_with_tools(tools, model):
    """Bind tools to a model and normalize its responses."""
    bound = model.bind_tools(tools)
    return RunnableLambda(lambda messages: _normalized(bound.invoke(messages)))


def build_model(tools: list) -> RunnableLambda:
    """Return the agent's chat model bound to ``tools``, with fallback.

    Both branches receive the same ``bind_tools`` schema (bound per backend)
    and the same content normalization so a fallback retry is identical to
    the original call.
    """
    if PRIMARY_LLM == "gemini":
        return _make_chain(
            _chain_with_tools(tools, _gemini),
            _chain_with_tools(tools, _kilo),
        )
    return _make_chain(
        _chain_with_tools(tools, _kilo),
        _chain_with_tools(tools, _gemini),
    )


# Plain (unbound) primary LLM for queries, routing, reports, and verification.
if PRIMARY_LLM == "gemini":
    llm = _make_chain(_gemini, _kilo)
else:
    llm = _make_chain(_kilo, _gemini)

# Gemini LLM for analysis — same fallback chain and contract as ``llm``.
gemini_llm = llm
