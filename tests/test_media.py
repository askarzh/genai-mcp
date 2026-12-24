"""On 2026-12-22 three calls in a row could not hand one JPEG to Gemini: the
files-mcp link is served as application/octet-stream, upload_file took no links,
and it did not look for a bare name in the shared directory. The picture that
Gemini then drew was dropped, because only response.text was returned."""

import base64
import email.message
import io
import os
import socket
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import media  # noqa: E402
import server  # noqa: E402

JPEG = b"\xff\xd8\xff\xe0" + b"j" * 300
PNG = b"\x89PNG\r\n\x1a\n" + b"p" * 30
WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8 "
HEIC = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00"
PDF = b"%PDF-1.7\n"
LINK = "https://files.example/dl/token"


def tool(name):
    registered = getattr(server, name)
    return getattr(registered, "fn", registered)


def response(text="answer", parts=()):
    content = SimpleNamespace(parts=list(parts))
    candidate = SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"), content=content,
                                grounding_metadata=None)
    return SimpleNamespace(text=text, candidates=[candidate], prompt_feedback=None, usage_metadata=None)


def image_part(data=PNG, mime_type="image/png", thought=None):
    return server.types.Part(inline_data=server.types.Blob(data=data, mime_type=mime_type), thought=thought)


class RecordingClient:
    def __init__(self):
        self.requests, self.uploads = [], []
        self.answer = response()
        self.models = SimpleNamespace(generate_content=self._generate)
        self.files = SimpleNamespace(upload=self._upload)

    def _generate(self, **request):
        self.requests.append(request)
        return self.answer

    def _upload(self, file, config):
        self.uploads.append((Path(file).read_bytes(), config.mime_type, config.display_name))
        return SimpleNamespace(name="files/x", uri="u", mime_type=config.mime_type, size_bytes=1, state="ACTIVE")


@pytest.fixture
def client(monkeypatch):
    recording = RecordingClient()
    monkeypatch.setattr(server, "client", recording)
    return recording


@pytest.fixture
def shared(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "SHARED_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def serve(monkeypatch):
    def install(data, content_type="application/octet-stream", filename=None):
        headers = email.message.Message()
        headers["Content-Type"] = content_type
        if filename:
            headers.add_header("Content-Disposition", "attachment", filename=("utf-8", "", filename))
        reply = io.BytesIO(data)
        reply.headers = headers
        monkeypatch.setattr(media, "_open_link", lambda url: reply)
    return install


@pytest.mark.parametrize("data,mime_type", [
    (JPEG, "image/jpeg"), (PNG, "image/png"), (WEBP, "image/webp"), (HEIC, "image/heic"),
])
def test_an_octet_stream_link_gets_its_type_from_the_content(client, serve, data, mime_type):
    serve(data)
    assert tool("generate_with_images")(prompt="p", images=[LINK])["text"] == "answer"
    blob = client.requests[0]["contents"][0].inline_data
    assert (blob.mime_type, blob.data) == (mime_type, data)


def test_a_link_to_a_web_page_is_not_sent_as_an_image(client, serve):
    serve(b"<html>", content_type="text/html")
    assert "not an image" in tool("generate_with_images")(prompt="p", images=[LINK])["error"]
    assert client.requests == []


def test_images_accept_a_shared_name_and_base64(client, shared):
    (shared / "portrait-ref.jpg").write_bytes(JPEG)
    tool("generate_with_images")(prompt="p", images=["portrait-ref.jpg", base64.b64encode(PNG * 40).decode()])
    jpeg, png, _ = client.requests[0]["contents"]
    assert (jpeg.inline_data.mime_type, png.inline_data.mime_type) == ("image/jpeg", "image/png")


def test_a_missing_image_name_is_not_decoded_as_base64(client, shared):
    assert "missing.jpg" in tool("generate_with_images")(prompt="p", images=["missing.jpg"])["error"]


def test_upload_finds_a_bare_name_in_the_shared_directory(client, shared):
    (shared / "portrait-ref.jpg").write_bytes(JPEG)
    assert tool("upload_file")("portrait-ref.jpg")["name"] == "files/x"
    assert client.uploads == [(JPEG, "image/jpeg", None)]


def test_upload_takes_a_link_with_its_name_and_type(client, serve):
    serve(b"OggS", filename="голос.ogg")
    assert tool("upload_file")(LINK)["name"] == "files/x"
    assert client.uploads == [(b"OggS", "audio/ogg", "голос.ogg")]


def test_upload_recognises_a_nameless_pdf(client, serve):
    serve(PDF)
    tool("upload_file")(LINK)
    assert client.uploads[0][1] == "application/pdf"


def test_upload_of_an_unknown_type_asks_for_mime_type(client, serve):
    serve(b"????")
    assert "mime_type" in tool("upload_file")(LINK)["error"]
    assert client.uploads == []


def test_a_missing_file_error_says_what_is_accepted(client, shared):
    error = tool("upload_file")("nope.pdf")["error"]
    assert "nope.pdf" in error and "https" in error and str(shared) in error


def test_a_download_over_the_limit_is_stopped(client, serve, monkeypatch):
    monkeypatch.setattr(media, "MAX_DOWNLOAD_BYTES", 10)
    serve(PDF * 2)
    assert "limit" in tool("upload_file")(LINK)["error"]
    assert client.uploads == []


def test_plain_http_is_refused(client):
    assert "https" in tool("upload_file")("http://example.com/a.pdf")["error"]


@pytest.mark.parametrize("address", [
    "127.0.0.1", "10.0.0.5", "172.18.0.7", "192.168.1.1", "169.254.169.254", "100.64.0.1",
    "::1", "fd00::1", "::ffff:127.0.0.1",
])
def test_links_to_internal_addresses_are_refused(monkeypatch, address):
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    monkeypatch.setattr(socket, "getaddrinfo",
                        lambda *a, **k: [(family, socket.SOCK_STREAM, 6, "", (address, 443))])
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("connected"))
    with pytest.raises(urllib.error.URLError, match="public"):
        media._open_link("https://innocent.example/a")


def test_the_checked_address_is_the_one_that_is_connected(monkeypatch):
    connected = []
    monkeypatch.setattr(socket, "getaddrinfo",
                        lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))])

    def refuse(address, timeout):
        connected.append(address)
        raise ConnectionRefusedError
    monkeypatch.setattr(socket, "create_connection", refuse)
    with pytest.raises(urllib.error.URLError):
        media._open_link("https://example.com/a")
    assert connected == [("93.184.216.34", 443)]


@pytest.mark.parametrize("target", ["http://127.0.0.1/", "file:///etc/passwd", "ftp://example.com/a"])
def test_a_redirect_cannot_leave_https(target):
    redirect = email.message.Message()
    redirect["Location"] = target
    request = media.urllib.request.Request("https://example.com/a")
    request.timeout = 1
    with pytest.raises(urllib.error.URLError):
        media._link_opener.error("http", request, io.BytesIO(), 302, "Found", redirect)


def test_a_returned_image_is_saved_and_named(client, shared):
    client.answer = response(text="Here it is", parts=[image_part()])
    result = tool("generate_text")(prompt="draw")
    assert result["text"] == "Here it is"
    saved = result["images"][0]
    assert saved["path"] == str(shared / saved["name"]) and saved["mime_type"] == "image/png"
    assert (shared / saved["name"]).read_bytes() == PNG
    assert saved["name"].startswith("gemini-") and saved["name"].endswith(".png")


def test_an_image_without_text_is_an_answer_not_an_error(client, shared):
    client.answer = response(text=None, parts=[image_part(thought=True), image_part(JPEG, "image/jpeg")])
    result = tool("generate_with_images")(prompt="p", images=[base64.b64encode(JPEG).decode()])
    assert "error" not in result
    assert [Path(i["name"]).suffix for i in result["images"]] == [".jpg"]


def test_an_image_that_cannot_be_saved_is_reported(client, monkeypatch, tmp_path):
    monkeypatch.setattr(media, "SHARED_DIR", tmp_path / "absent")
    client.answer = response(parts=[image_part()])
    result = tool("generate_text")(prompt="draw")
    assert result["text"] == "answer" and "error" in result["images"][0]


def test_a_plot_from_code_execution_is_saved(client, shared):
    client.answer = response(parts=[image_part()])
    part = tool("code_execution")(prompt="plot")["parts"][0]
    assert part["type"] == "image" and (shared / part["name"]).exists()
