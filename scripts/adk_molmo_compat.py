"""
ADK ⇄ Molmo 2 compatibility shim.

Molmo 2's vLLM chat template (Qwen3-based) does not accept a `system` role
message — it returns `400 BadRequestError: "Conversation roles must alternate
user/assistant/user/assistant/..."` when any message in the request has
`role="system"`.

ADK's `LlmAgent` + `_IdentityLlmRequestProcessor` unconditionally adds a
system message (`"You are an agent. Your internal name is \"...\""`) to every
request, regardless of whether you set `instruction` on the LlmAgent. That
system message is then forwarded to the backend via `google.adk.models.lite_llm.LiteLlm`.

This module provides `MolmoFriendlyLiteLlm`, a drop-in subclass of ADK's
LiteLlm that swaps in a `LiteLLMClient` whose `acompletion` method
**collapses all `system` messages into a prefix on the first `user` message**
before forwarding to `litellm.acompletion`. This works for:

- Text content (string messages)
- Multimodal content (list-of-parts messages) — the system prefix is
  inserted as a leading `{"type": "text", "text": ...}` part before the
  first user message's existing parts

Usage:

    from scripts.adk_molmo_compat import MolmoFriendlyLiteLlm
    from google.adk.agents import LlmAgent

    target = LlmAgent(
        name="molmo2_target",
        model=MolmoFriendlyLiteLlm(
            model="hosted_vllm/allenai/Molmo2-8B",
            api_base="http://127.0.0.1:8100/v1",
            api_key="EMPTY",
        ),
        instruction="You are a concise assistant. Answer in one sentence.",
    )

No other changes to your LlmAgent / Runner / gepa-adk code are needed.
"""
from __future__ import annotations

from typing import Any, Union

from google.adk.models.lite_llm import LiteLLMClient, LiteLlm
from litellm.types.utils import ModelResponse
from litellm import CustomStreamWrapper


def _collapse_system_to_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse `system` role messages into a prefix on the first `user` message.

    - Concatenates all system-message contents (with newlines between) into
      a single prefix string.
    - Prepends that prefix to the first user message encountered.
    - Drops the original system messages.
    - Leaves assistant / tool / other messages unchanged.
    - Handles both string content and list-of-parts (multimodal) content.
    """
    # Collect system content
    system_chunks: list[str] = []
    non_system: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content")
            if isinstance(content, str):
                system_chunks.append(content)
            elif isinstance(content, list):
                # Rare: multimodal system content. Flatten text parts only.
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        system_chunks.append(part.get("text", ""))
            # else: skip unknown shapes
        else:
            non_system.append(msg)

    if not system_chunks:
        return messages  # nothing to collapse

    prefix = "\n\n".join(chunk.strip() for chunk in system_chunks if chunk.strip())
    if not prefix:
        return non_system

    # Find first user message and prepend the prefix
    result: list[dict[str, Any]] = []
    injected = False
    for msg in non_system:
        if not injected and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                new_msg = {**msg, "content": f"{prefix}\n\n{content}"}
            elif isinstance(content, list):
                new_parts = [{"type": "text", "text": prefix}] + list(content)
                new_msg = {**msg, "content": new_parts}
            else:
                # Unknown content shape — insert a text-only user message before
                new_msg = msg
                result.append({"role": "user", "content": prefix})
            result.append(new_msg)
            injected = True
        else:
            result.append(msg)

    if not injected:
        # No user message to attach to — inject a new one at the start
        result.insert(0, {"role": "user", "content": prefix})

    return result


class _SystemCollapsingLiteLLMClient(LiteLLMClient):
    """LiteLLMClient that preprocesses messages to collapse system → user."""

    async def acompletion(
        self, model, messages, tools, **kwargs
    ) -> Union[ModelResponse, CustomStreamWrapper]:
        messages = _collapse_system_to_user(messages)
        return await super().acompletion(
            model=model, messages=messages, tools=tools, **kwargs
        )

    def completion(self, model, messages, tools, stream=False, **kwargs):
        messages = _collapse_system_to_user(messages)
        return super().completion(
            model=model, messages=messages, tools=tools, stream=stream, **kwargs
        )


class MolmoFriendlyLiteLlm(LiteLlm):
    """Drop-in LiteLlm subclass that collapses system messages for Molmo 2.

    Use this instead of `LiteLlm` anywhere you need to talk to a vLLM-served
    Molmo 2 via ADK's LlmAgent. Fully API-compatible otherwise.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Swap in our system-collapsing client. LiteLlm uses self.llm_client
        # for the actual LiteLLM calls (see generate_content_async → llm_client.acompletion).
        self.llm_client = _SystemCollapsingLiteLLMClient()
