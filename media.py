"""Files going to Gemini and images coming back: paths, https links, types."""

import http.client
import ipaddress
import mimetypes
import os
import socket
import ssl
import tempfile
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator, Optional
from urllib.parse import unquote, urlsplit

SHARED_DIR = Path(os.environ.get("GEMINI_SHARED_DIR", "/shared"))
MAX_DOWNLOAD_BYTES = int(os.environ.get("GEMINI_MAX_DOWNLOAD_BYTES", str(100 * 1024 * 1024)))
LINK_TIMEOUT_SECONDS = 30
CHUNK_BYTES = 1024 * 1024
GENERIC_MIME_TYPES = {"application/octet-stream", "binary/octet-stream"}

EXTRA_MIME_TYPES = {
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".weba": "audio/webm",
    ".mkv": "video/x-matroska",
    ".3gp": "video/3gpp",
    ".heic": "image/heic",
    ".heif": "image/heif",
}
for _extension, _mime_type in EXTRA_MIME_TYPES.items():
    mimetypes.add_type(_mime_type, _extension)


def guess_mime_type(path: Path) -> Optional[str]:
    """MIME type from the file name, or None if the extension is unknown.

    python:3.12-slim has no /etc/mime.types, and the built-in table of Python
    lacks .ogg, .oga and .m4a. EXTRA_MIME_TYPES closes these gaps, because the
    google-genai SDK refuses an upload when it cannot find the type.
    """
    return mimetypes.guess_type(path.name)[0]


def sniff_mime_type(head: bytes) -> Optional[str]:
    """MIME type of an image or a PDF from its first bytes, or None."""
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"hevc", b"hevx"):
        return "image/heic"
    if head[4:8] == b"ftyp" and head[8:12] in (b"mif1", b"msf1"):
        return "image/heif"
    if head.startswith(b"%PDF-"):
        return "application/pdf"
    return None


def is_link(source: str) -> bool:
    return source.lower().startswith(("http://", "https://"))


def find_local_file(name: str) -> Optional[Path]:
    """The file at this path, or with this name in SHARED_DIR, or None."""
    for candidate in (Path(name), SHARED_DIR / name):
        try:
            if candidate.is_file():
                return candidate
        except (OSError, ValueError):
            continue
    return None


def missing_file_error(name: str) -> FileNotFoundError:
    return FileNotFoundError(
        f"File not found: {name[:200]}. Give an https link, a file name in {SHARED_DIR}, "
        "or a path that the server can read."
    )


def _connect_to_public_address(host: str, port: int, timeout: float) -> socket.socket:
    """Connect to `host`, but only at a public address.

    The address that is checked is the address that is connected, so a second
    DNS answer cannot send the request to the internal network.
    """
    failure: Optional[OSError] = None
    for *_, socket_address in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
        address = ipaddress.ip_address(socket_address[0].split("%")[0])
        address = getattr(address, "ipv4_mapped", None) or address
        if not address.is_global:
            continue
        try:
            return socket.create_connection((str(address), port), timeout=timeout)
        except OSError as error:
            failure = error
    raise failure or OSError(f"{host} has no public address, and internal addresses are not allowed")


class _PublicHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, *, tls_context: ssl.SSLContext, **options):
        super().__init__(host, context=tls_context, **options)
        self._tls_context = tls_context

    def connect(self) -> None:
        plain_socket = _connect_to_public_address(self.host, self.port, self.timeout)
        self.sock = self._tls_context.wrap_socket(plain_socket, server_hostname=self.host)


class _PublicHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self) -> None:
        super().__init__()
        self._tls_context = ssl.create_default_context()

    def https_open(self, request):
        return self.do_open(_PublicHTTPSConnection, request, tls_context=self._tls_context)


def _build_link_opener() -> urllib.request.OpenerDirector:
    """An opener that knows https only, so a redirect cannot reach http, ftp or file."""
    opener = urllib.request.OpenerDirector()
    for handler in (
        _PublicHTTPSHandler(),
        urllib.request.HTTPRedirectHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
        urllib.request.UnknownHandler(),
    ):
        opener.add_handler(handler)
    opener.addheaders = [("User-Agent", "genai-mcp")]
    return opener


_link_opener = _build_link_opener()


def _open_link(url: str):
    if not url.lower().startswith("https://"):
        raise ValueError(f"Only https links are accepted: {url}")
    return _link_opener.open(url, timeout=LINK_TIMEOUT_SECONDS)


def _copy_limited(source: BinaryIO, target: BinaryIO) -> None:
    copied = 0
    while chunk := source.read(CHUNK_BYTES):
        copied += len(chunk)
        if copied > MAX_DOWNLOAD_BYTES:
            raise ValueError(f"The file is larger than the download limit of {MAX_DOWNLOAD_BYTES} bytes.")
        target.write(chunk)


@contextmanager
def downloaded(url: str) -> Iterator[tuple[Path, Optional[str], Optional[str]]]:
    """Temporary copy of a link, with its file name and its MIME type if known."""
    with _open_link(url) as reply, tempfile.NamedTemporaryFile(prefix="genai-mcp-") as copy:
        _copy_limited(reply, copy)
        copy.flush()
        name = reply.headers.get_filename() or unquote(Path(urlsplit(url).path).name)
        served_type = reply.headers.get_content_type() if reply.headers.get("Content-Type") else None
        path = Path(copy.name)
        mime_type = file_mime_type(path, name)
        if mime_type is None and served_type not in GENERIC_MIME_TYPES:
            mime_type = served_type
        yield path, name or None, mime_type


def file_mime_type(path: Path, name: Optional[str] = None) -> Optional[str]:
    """MIME type from the content if it is an image or a PDF, otherwise from the name."""
    with path.open("rb") as file:
        head = file.read(16)
    return sniff_mime_type(head) or guess_mime_type(Path(name or path.name))


def save_image(data: bytes, mime_type: str) -> dict:
    """Write an image from Gemini to SHARED_DIR and describe where it is."""
    extension = mimetypes.guess_extension(mime_type) or ".bin"
    path = SHARED_DIR / f"gemini-{uuid.uuid4().hex[:12]}{extension}"
    try:
        path.write_bytes(data)
    except OSError as error:
        return {"error": f"Gemini returned an image, but it could not be saved: {error}", "mime_type": mime_type}
    return {"name": path.name, "path": str(path), "mime_type": mime_type, "size_bytes": len(data)}
