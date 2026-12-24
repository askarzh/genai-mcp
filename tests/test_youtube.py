"""generate_with_files passed every URI to client.files.get(), so a YouTube link
died in the SDK with "IndexError: list index out of range" before any request.
Gemini takes public YouTube videos directly through file_data.file_uri."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server  # noqa: E402

generate_with_files = getattr(server.generate_with_files, "fn", server.generate_with_files)

VIDEO_ID = "jNQXAC9IVRw"
CANONICAL_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"


class RecordingClient:
    def __init__(self, uploaded_mime_type):
        self.requested_files = []
        self.requests = []
        self.uploaded_mime_type = uploaded_mime_type
        self.files = SimpleNamespace(get=self._get_file)
        self.models = SimpleNamespace(generate_content=self._generate)

    def _get_file(self, name):
        self.requested_files.append(name)
        return SimpleNamespace(uri="https://files.example/abc123", mime_type=self.uploaded_mime_type)

    def _generate(self, **request):
        self.requests.append(request)
        return SimpleNamespace(text="answer", candidates=[], prompt_feedback=None, usage_metadata=None)


@pytest.fixture
def install_client(monkeypatch):
    def install(uploaded_mime_type="application/pdf"):
        client = RecordingClient(uploaded_mime_type)
        monkeypatch.setattr(server, "client", client)
        return client
    return install


@pytest.mark.parametrize("url", [
    CANONICAL_URL,
    f"http://youtube.com/watch?v={VIDEO_ID}",
    f"https://m.youtube.com/watch?feature=share&v={VIDEO_ID}&t=37s",
    f"https://music.youtube.com/watch?v={VIDEO_ID}&list=RDAMVM",
    f"https://youtu.be/{VIDEO_ID}?si=abc",
    f"https://www.youtube.com/shorts/{VIDEO_ID}",
    f"https://www.youtube.com/live/{VIDEO_ID}?feature=share",
    f"https://www.youtube.com/embed/{VIDEO_ID}",
    f"https://www.youtube-nocookie.com/embed/{VIDEO_ID}",
])
def test_every_youtube_link_form_goes_straight_to_gemini(install_client, url):
    client = install_client()
    result = generate_with_files(prompt="transcribe", file_uris=[url])
    assert result["text"] == "answer"
    assert client.requested_files == []
    video_part, prompt = client.requests[0]["contents"]
    assert video_part.file_data.file_uri == CANONICAL_URL
    assert video_part.video_metadata is None
    assert prompt == "transcribe"
    assert client.requests[0]["config"] is None


@pytest.mark.parametrize("segment,start_offset,end_offset", [
    ({"start_s": 0, "end_s": 764}, "0s", "764s"),
    ({"start_s": 37}, "37s", None),
    ({"end_s": 764}, None, "764s"),
])
def test_segment_seconds_become_offsets(install_client, segment, start_offset, end_offset):
    client = install_client()
    generate_with_files(prompt="p", file_uris=[CANONICAL_URL], **segment)
    metadata = client.requests[0]["contents"][0].video_metadata
    assert (metadata.start_offset, metadata.end_offset) == (start_offset, end_offset)


def test_a_segment_also_applies_to_an_uploaded_video(install_client):
    client = install_client(uploaded_mime_type="video/mp4")
    generate_with_files(prompt="p", file_uris=["files/abc123"], start_s=5, end_s=9)
    part = client.requests[0]["contents"][0]
    assert part.file_data.file_uri == "https://files.example/abc123"
    assert (part.video_metadata.start_offset, part.video_metadata.end_offset) == ("5s", "9s")


def test_a_segment_without_any_video_is_refused_not_ignored(install_client):
    client = install_client(uploaded_mime_type="application/pdf")
    result = generate_with_files(prompt="p", file_uris=["files/abc123"], start_s=5)
    assert "video" in result["error"]
    assert client.requests == []


@pytest.mark.parametrize("segment", [
    {"start_s": -1}, {"end_s": 0}, {"start_s": 10, "end_s": 10}, {"start_s": 10, "end_s": 5},
])
def test_an_impossible_segment_is_a_clear_error(install_client, segment):
    client = install_client()
    result = generate_with_files(prompt="p", file_uris=[CANONICAL_URL], **segment)
    assert "start_s" in result["error"]
    assert client.requests == []


def test_low_resolution_reaches_the_config(install_client):
    client = install_client()
    generate_with_files(prompt="p", file_uris=[CANONICAL_URL], low_resolution=True)
    resolution = client.requests[0]["config"].media_resolution
    assert resolution == server.types.MediaResolution.MEDIA_RESOLUTION_LOW


@pytest.mark.parametrize("url", [
    "https://example.com/article",
    "http://example.com/video.mp4",
    "https://www.youtube.com/@jawed",
    "https://www.youtube.com/channel/UC4QobU6STFB0P71PMvOGN5A",
    "https://www.youtube.com/playlist?list=PL123",
    "https://www.youtube.com/watch?v=short",
    f"https://youtube.com.example.com/watch?v={VIDEO_ID}",
    f"https://youtube.com@example.com/watch?v={VIDEO_ID}",
    f"https://notyoutube.com/watch?v={VIDEO_ID}",
])
def test_other_links_explain_which_tool_to_use(install_client, url):
    client = install_client()
    result = generate_with_files(prompt="p", file_uris=[url])
    assert url in result["error"]
    assert "analyze_url" in result["error"] and "upload_file" in result["error"]
    assert client.requested_files == [] and client.requests == []


@pytest.mark.parametrize("uri", [
    "files/abc123",
    "https://generativelanguage.googleapis.com/v1beta/files/abc123",
])
def test_file_api_names_and_uris_work_as_before(install_client, uri):
    client = install_client()
    result = generate_with_files(prompt="p", file_uris=[uri])
    assert result["text"] == "answer"
    assert client.requested_files == [uri]
    part = client.requests[0]["contents"][0]
    assert part.file_data.file_uri == "https://files.example/abc123"
    assert part.file_data.mime_type == "application/pdf"
    assert part.video_metadata is None
