"""search_grounded_generate ran for 222 s on 2026-12-19, far past the time that a
Claude connector waits. Every tool that generates now runs as a job."""

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server  # noqa: E402

YOUTUBE = "https://youtu.be/jNQXAC9IVRw"
CALLS = {
    "generate_text": {"prompt": "p"},
    "chat": {"messages": [server.ChatMessage(role="user", text="p")]},
    "search_grounded_generate": {"prompt": "p"},
    "analyze_url": {"prompt": "p", "urls": ["https://example.com"]},
    "code_execution": {"prompt": "p"},
    "generate_with_images": {"prompt": "p", "images": ["iVBORw0KGgo="]},
    "generate_with_files": {"prompt": "p", "file_uris": [YOUTUBE]},
}


def tool(name):
    registered = getattr(server, name)
    return getattr(registered, "fn", registered)


def install(monkeypatch, generate):
    monkeypatch.setattr(server, "client", SimpleNamespace(models=SimpleNamespace(generate_content=generate)))


@pytest.mark.parametrize("name", CALLS)
def test_a_slow_call_becomes_a_job(monkeypatch, name):
    release = threading.Event()
    grounding = SimpleNamespace(grounding_chunks=[], web_search_queries=["q"])
    candidate = SimpleNamespace(finish_reason=None, content=SimpleNamespace(
        parts=[server.types.Part(text="late")]), grounding_metadata=grounding)

    def generate(**request):
        release.wait(5)
        return SimpleNamespace(text="late", candidates=[candidate], prompt_feedback=None, usage_metadata=None)

    install(monkeypatch, generate)
    monkeypatch.setattr(server, "JOB_WAIT_SECONDS", 0.05)
    first = tool(name)(**CALLS[name])
    assert first["status"] == "processing"
    release.set()
    monkeypatch.setattr(server, "JOB_WAIT_SECONDS", 5)
    result = tool("get_result")(first["job_id"])
    assert "late" in str(result.get("text") or result.get("parts"))
    if name == "search_grounded_generate":
        assert result["grounding"]["queries"] == ["q"]


@pytest.mark.parametrize("name", CALLS)
def test_an_api_error_comes_back_with_its_message(monkeypatch, name):
    def generate(**request):
        raise RuntimeError("503 UNAVAILABLE")
    install(monkeypatch, generate)
    assert "503 UNAVAILABLE" in tool(name)(**CALLS[name])["error"]


@pytest.mark.parametrize("flags,resolution", [
    ({"high_resolution": True}, "MEDIA_RESOLUTION_HIGH"), ({"low_resolution": True}, "MEDIA_RESOLUTION_LOW"),
])
def test_resolution_flags_reach_the_config(monkeypatch, flags, resolution):
    configs = []

    def generate(**request):
        configs.append(request["config"])
        return SimpleNamespace(text="ok", candidates=[], prompt_feedback=None, usage_metadata=None)
    install(monkeypatch, generate)
    tool("generate_with_files")(prompt="p", file_uris=[YOUTUBE], **flags)
    assert configs[0].media_resolution.name == resolution


def test_both_resolution_flags_are_refused(monkeypatch):
    install(monkeypatch, lambda **request: pytest.fail("called"))
    result = tool("generate_with_files")(prompt="p", file_uris=[YOUTUBE], low_resolution=True, high_resolution=True)
    assert "low_resolution" in result["error"]
