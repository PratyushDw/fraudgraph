"""A scripted stand-in for Gemini, so ADK agents and workflows run offline ($0).

Each agent gets a list of steps; every model call from that agent consumes the next
step. A step is a list of parts: ("call", tool_name, args) for a function call,
("text", "...") for text, or a callable(llm_request) returning such a list (used to
build a case file from tool results already in the conversation).
"""

from __future__ import annotations

import itertools
from typing import Any

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

AGENT_MARKERS = {"triage": "You are the Triage Agent",
                 "investigator": "You are the Investigator Agent",
                 "casefile": "You are the Case-File Agent"}
_ids = itertools.count(1)


def agent_of(llm_request) -> str:
    text = str(llm_request.config.system_instruction or "")
    for agent, marker in AGENT_MARKERS.items():
        if marker in text:
            return agent
    return "other"


def function_responses(llm_request) -> dict[str, list[Any]]:
    """Tool name -> responses already returned in this request's conversation."""
    out: dict[str, list[Any]] = {}
    for content in llm_request.contents or []:
        for part in content.parts or []:
            if part.function_response:
                out.setdefault(part.function_response.name, []).append(
                    part.function_response.response)
    return out


class ScriptedLlm(BaseLlm):
    model: str = "scripted-offline"
    script: dict[str, list] = {}
    requests: list = []

    async def generate_content_async(self, llm_request, stream: bool = False):
        agent = agent_of(llm_request)
        self.requests.append((agent, llm_request))
        steps = self.script.get(agent) or [[("text", f"[{agent}] done")]]
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        if callable(step):
            step = step(llm_request)
        parts = []
        for item in step:
            if item[0] == "call":
                parts.append(types.Part(function_call=types.FunctionCall(
                    name=item[1], args=item[2], id=f"call-{next(_ids)}")))
            else:
                parts.append(types.Part(text=item[1]))
        yield LlmResponse(
            content=types.Content(role="model", parts=parts),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=1000, candidates_token_count=100,
                thoughts_token_count=50, total_token_count=1150))
