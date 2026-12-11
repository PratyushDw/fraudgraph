"""Model settings reach Gemini as intended: checked with ADK's real Gemini model class and
a recording stand-in for the google-genai client, with outbound network blocked ($0)."""

import asyncio
import socket

import pytest
from google.adk import Runner
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agents.fraud_desk import agent as fd


@pytest.fixture
def recorded_requests(monkeypatch):
    real_connect = socket.socket.connect

    def loopback_only(self, address, *a, **k):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise RuntimeError(f"network call attempted: {address}")
        return real_connect(self, address, *a, **k)

    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    calls = []

    def response():
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(
                role="model", parts=[types.Part(text="ok")]),
                finish_reason=types.FinishReason.STOP)],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=10, candidates_token_count=2, total_token_count=12))

    class Models:
        async def generate_content(self, *, model, contents, config=None, **kw):
            calls.append((model, config))
            return response()

        async def generate_content_stream(self, *, model, contents, config=None, **kw):
            calls.append((model, config))

            async def gen():
                yield response()
            return gen()

    class Client:
        aio = type("Aio", (), {"models": Models()})()
        vertexai = False
        _api_client = type("Api", (), {"vertexai": False})()

    monkeypatch.setattr(Gemini, "api_client", property(lambda self: Client()))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "FALSE")
    return calls


def _run(agent):
    async def go():
        ss = InMemorySessionService()
        runner = Runner(agent=agent, app_name="t", session_service=ss)
        s = await ss.create_session(app_name="t", user_id="u")
        async for _ in runner.run_async(user_id="u", session_id=s.id, new_message=types.Content(
                role="user", parts=[types.Part(text="hi")])):
            pass
        await runner.close()
    asyncio.run(go())


def test_defaults():
    assert fd.MODEL == "gemini-3.8-flash" and fd.THINKING_LEVEL == "low"


@pytest.mark.parametrize("level", ["low", "medium"])
def test_request_carries_model_and_thinking_level(recorded_requests, level):
    agent = LlmAgent(name="probe", model=fd.MODEL, instruction="Say ok.",
                     generate_content_config=fd.generate_content_config(level))
    _run(agent)
    model, config = recorded_requests[-1]
    assert model == "gemini-3.8-flash"
    assert config.thinking_config.thinking_level == types.ThinkingLevel[level.upper()]
    assert config.thinking_config.thinking_budget is None


@pytest.mark.parametrize("bad", ["high", "minimal", "none"])
def test_only_low_or_medium(bad):
    with pytest.raises(ValueError):
        fd.generate_content_config(bad)


def test_all_three_agents_get_the_config(monkeypatch):
    import google.adk.agents as adk_agents

    built = []

    class Recording(LlmAgent):
        def __init__(self, **kw):
            super().__init__(**kw)
            built.append(self)

    monkeypatch.setattr(adk_agents, "LlmAgent", Recording)
    graph = fd.graph_toolset()                      # constructed, never started
    fd.build_fraud_desk(graph)
    assert [a.name for a in built] == ["triage", "investigator", "casefile"]
    for a in built:
        assert a.model == "gemini-3.8-flash"
        assert a.generate_content_config.thinking_config.thinking_level == types.ThinkingLevel.LOW
