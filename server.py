import base64
import binascii
import os
import re
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Optional
from urllib.parse import parse_qs, urlsplit

from fastmcp import FastMCP
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

import media

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is required")

DEFAULT_MODEL = os.environ.get("GEMINI_DEFAULT_MODEL", "gemini-2.5-flash")
DEFAULT_EMBED_MODEL = os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001")

client = genai.Client(api_key=GEMINI_API_KEY)

mcp = FastMCP(
    name="gemini",
    instructions=(
        "Tools for Google Gemini. "
        "For multi-turn dialog pass prior turns to `chat`. "
        "For answers grounded in the live web use `search_grounded_generate`. "
        "To analyze specific web pages use `analyze_url`. "
        "To watch or transcribe a public YouTube video pass its link to "
        "`generate_with_files`, without an upload. "
        "For numeric/data tasks needing computation use `code_execution`. "
        "Large files (PDF, audio, video) should be sent via `upload_file` first, "
        "then referenced by URI in `generate_with_files`. "
        "`upload_file` and `generate_with_images` take https links and the names "
        "of files in the shared directory of the Files MCP. "
        "If a tool answers 'processing', collect the result with "
        "`get_result(job_id)`. Images that Gemini returns are saved to the "
        "shared directory and listed in `images`."
    ),
)


def _usage(response) -> Optional[dict]:
    u = getattr(response, "usage_metadata", None)
    if not u:
        return None
    return {
        "prompt_tokens": getattr(u, "prompt_token_count", None),
        "output_tokens": getattr(u, "candidates_token_count", None),
        "total_tokens": getattr(u, "total_token_count", None),
        "thoughts_tokens": getattr(u, "thoughts_token_count", None),
    }


def _build_config(
    system_instruction: Optional[str] = None,
    temperature: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
    thinking_budget: Optional[int] = None,
    tools: Optional[list] = None,
    media_resolution: Optional[types.MediaResolution] = None,
) -> Optional[types.GenerateContentConfig]:
    kwargs: dict = {}
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_output_tokens is not None:
        kwargs["max_output_tokens"] = max_output_tokens
    if thinking_budget is not None:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
    if tools:
        kwargs["tools"] = tools
    if media_resolution is not None:
        kwargs["media_resolution"] = media_resolution
    return types.GenerateContentConfig(**kwargs) if kwargs else None


def _load_image_part(image: str) -> types.Part:
    if media.is_link(image):
        with media.downloaded(image) as (path, _, mime_type):
            data = path.read_bytes()
    elif local_file := media.find_local_file(image):
        data, mime_type = local_file.read_bytes(), media.file_mime_type(local_file)
    else:
        try:
            data = base64.b64decode("".join(image.split()), validate=True)
        except (binascii.Error, ValueError):
            raise media.missing_file_error(image) from None
        mime_type = media.sniff_mime_type(data)
    if not (mime_type or "").startswith("image/"):
        raise ValueError(f"{image[:200]} is not an image that Gemini can read (type: {mime_type or 'unknown'}).")
    return types.Part.from_bytes(data=data, mime_type=mime_type)


_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}
_YOUTUBE_ID_PATH = re.compile(r"/(?:shorts|live|embed)/([^/]+)/?")
_YOUTUBE_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")


def _youtube_watch_url(uri: str) -> Optional[str]:
    """Canonical watch URL for a link to one YouTube video, or None for anything else."""
    link = urlsplit(uri)
    if link.scheme not in ("http", "https"):
        return None
    video_id = None
    if link.hostname == "youtu.be":
        video_id = link.path.strip("/")
    elif link.hostname in _YOUTUBE_HOSTS:
        if link.path.rstrip("/") == "/watch":
            video_id = parse_qs(link.query).get("v", [None])[0]
        elif path_match := _YOUTUBE_ID_PATH.fullmatch(link.path):
            video_id = path_match.group(1)
    if video_id and _YOUTUBE_VIDEO_ID.fullmatch(video_id):
        return f"https://www.youtube.com/watch?v={video_id}"
    return None


def _video_segment(start_s: Optional[int], end_s: Optional[int]) -> Optional[types.VideoMetadata]:
    """Offsets for the part of the video to use, or None for the whole video."""
    if start_s is None and end_s is None:
        return None
    if (start_s or 0) < 0 or (end_s is not None and end_s <= (start_s or 0)):
        raise ValueError(
            f"start_s must be 0 or more and end_s must be greater than start_s "
            f"(got start_s={start_s}, end_s={end_s})."
        )
    return types.VideoMetadata(
        start_offset=None if start_s is None else f"{start_s}s",
        end_offset=None if end_s is None else f"{end_s}s",
    )


def _load_file_part(uri: str, segment: Optional[types.VideoMetadata]) -> types.Part:
    """Part for a YouTube link or a File API file; `segment` applies to videos only."""
    youtube_url = _youtube_watch_url(uri)
    if youtube_url:
        return types.Part(file_data=types.FileData(file_uri=youtube_url), video_metadata=segment)
    link = urlsplit(uri)
    is_file_api_uri = link.scheme == "https" and "/files/" in link.path
    if link.scheme in ("http", "https") and not is_file_api_uri:
        raise ValueError(
            f"{uri} is neither a YouTube video nor a File API file. "
            "Use analyze_url for a web page. For any other file, call upload_file "
            "first and pass the 'files/...' name that it returns."
        )
    uploaded = client.files.get(name=uri)
    part = types.Part.from_uri(file_uri=uploaded.uri, mime_type=uploaded.mime_type)
    if segment and (uploaded.mime_type or "").startswith("video/"):
        part.video_metadata = segment
    return part


def _extract_grounding(response) -> Optional[dict]:
    try:
        meta = response.candidates[0].grounding_metadata
    except (AttributeError, IndexError):
        return None
    if not meta:
        return None
    sources = []
    for c in getattr(meta, "grounding_chunks", []) or []:
        web = getattr(c, "web", None)
        if web:
            sources.append({"uri": web.uri, "title": web.title})
    return {
        "queries": list(getattr(meta, "web_search_queries", []) or []),
        "sources": sources,
    }


JOB_WAIT_SECONDS = float(os.environ.get("GEMINI_JOB_WAIT_SECONDS", "20"))
JOB_KEEP_SECONDS = 3600
_job_pool = ThreadPoolExecutor(max_workers=16, thread_name_prefix="gemini-job")
_jobs: dict[str, tuple[Future, float]] = {}
_jobs_lock = threading.Lock()


def _start_job(work) -> dict:
    """Run `work` in the background and return its result, or a job_id if it is slow.

    A Claude connector stops waiting after ~30 s and Gemini can take minutes.
    After JOB_WAIT_SECONDS the caller gets a job_id for `get_result`. Finished
    jobs are kept for JOB_KEEP_SECONDS.
    """
    job_id = uuid.uuid4().hex[:12]
    with _jobs_lock:
        now = time.monotonic()
        for jid in [j for j, (f, t) in _jobs.items() if f.done() and now - t > JOB_KEEP_SECONDS]:
            del _jobs[jid]
        _jobs[job_id] = (_job_pool.submit(work), now)
    return _collect(job_id)


def _collect(job_id: str) -> dict:
    with _jobs_lock:
        entry = _jobs.get(job_id)
    if entry is None:
        return {"error": f"unknown job_id {job_id!r} (results are kept for an hour)"}
    future, started = entry
    try:
        return future.result(timeout=JOB_WAIT_SECONDS)
    except FutureTimeout:
        return {
            "status": "processing",
            "job_id": job_id,
            "elapsed_s": round(time.monotonic() - started),
            "retry_after_s": 15,
            "message": "Gemini is still working on this. Call get_result(job_id) "
                       "in about 15 s; the job keeps running meanwhile.",
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:500]}"}


_REASONS = {
    "RECITATION": "Gemini declined to reproduce text verbatim (RECITATION): the "
                  "content matches published material, as standard contracts "
                  "often do. Ask for analysis or a summary instead, or extract "
                  "the text with the Files MCP (local OCR).",
    "SAFETY": "Gemini blocked the answer on safety grounds (SAFETY).",
    "MAX_TOKENS": "The answer hit the output limit before any text was produced (MAX_TOKENS).",
}


def _content_parts(response) -> list:
    return [
        part
        for candidate in getattr(response, "candidates", None) or []
        for part in getattr(getattr(candidate, "content", None), "parts", None) or []
    ]


def _save_image_part(part) -> Optional[dict]:
    """Save the image in a response part, or None if it has none or is only a draft."""
    blob = getattr(part, "inline_data", None)
    if not blob or not blob.data or getattr(part, "thought", None):
        return None
    if not (blob.mime_type or "").startswith("image/"):
        return None
    return media.save_image(blob.data, blob.mime_type)


def _answer(response, model: str) -> dict:
    """Text, saved images and usage, or — when Gemini produced neither — why not."""
    text = getattr(response, "text", None)
    images = [saved for part in _content_parts(response) if (saved := _save_image_part(part))]
    if text or images:
        answer = {"text": text, "model": model, "usage": _usage(response)}
        return {**answer, "images": images} if images else answer
    reason = None
    try:
        fr = response.candidates[0].finish_reason
        reason = getattr(fr, "name", None) or str(fr)
    except (AttributeError, IndexError, TypeError):
        pass
    block = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
    if block:
        reason = getattr(block, "name", None) or str(block)
    return {
        "error": _REASONS.get(reason or "", f"Gemini returned no text (finish_reason={reason})."),
        "finish_reason": reason,
        "model": model,
        "usage": _usage(response),
    }


def _generate(model: str, contents, config: Optional[types.GenerateContentConfig]) -> dict:
    """Generate as a job; a slow answer comes back through `get_result`."""
    return _start_job(
        lambda: _answer(client.models.generate_content(model=model, contents=contents, config=config), model)
    )


class ChatMessage(BaseModel):
    role: str = Field(description="'user' or 'model'")
    text: str


@mcp.tool(annotations={"readOnlyHint": True})
def generate_text(
    prompt: str,
    model: str = DEFAULT_MODEL,
    system_instruction: Optional[str] = None,
    temperature: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
    thinking_budget: Optional[int] = None,
) -> dict:
    """Generate text from Gemini. Slow answers return status 'processing' with a job_id for get_result.

    With an image model (see list_models) the pictures are saved and listed in `images`.
    thinking_budget: 0 disables thinking, -1 lets the model decide, positive integer caps thinking tokens.
    Only applies to thinking-capable models (gemini-2.5-*).
    """
    config = _build_config(
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        thinking_budget=thinking_budget,
    )
    return _generate(model, prompt, config)


@mcp.tool(annotations={"readOnlyHint": True})
def generate_with_images(
    prompt: str,
    images: list[str],
    model: str = DEFAULT_MODEL,
    system_instruction: Optional[str] = None,
) -> dict:
    """Generate against one or more images, or edit them with an image model.

    Each `images` entry may be an https link (a Files MCP download link too),
    the name of a file in the shared directory, a path on the server, or a raw
    base64 string. Images that Gemini returns are saved and listed in `images`.
    Slow answers return status 'processing' with a job_id for get_result.
    """

    def work() -> dict:
        contents = [*(_load_image_part(image) for image in images), prompt]
        config = _build_config(system_instruction=system_instruction)
        response = client.models.generate_content(model=model, contents=contents, config=config)
        return _answer(response, model)

    return _start_job(work)


@mcp.tool(annotations={"readOnlyHint": True})
def generate_with_files(
    prompt: str,
    file_uris: list[str],
    model: str = DEFAULT_MODEL,
    system_instruction: Optional[str] = None,
    start_s: Optional[int] = None,
    end_s: Optional[int] = None,
    low_resolution: bool = False,
    high_resolution: bool = False,
) -> dict:
    """Generate against public YouTube videos or files uploaded via `upload_file`.

    Each entry is a YouTube video link (no upload needed) or a file resource
    name (e.g. 'files/abc123') returned by upload_file. Uploads may be PDFs,
    audio, video, or images.
    start_s, end_s: use only this part of each video, in seconds. A time in the
    link itself (t=37s) is ignored.
    low_resolution: force ~90 tokens per second of video. Current models already
    use this by default, so set it only for a model that costs more.
    high_resolution: ~290 tokens per second of video, for small on-screen text.
    Long inputs can take minutes: after ~20 s this returns status 'processing'
    with a job_id — collect the answer with get_result(job_id). If Gemini
    declines, `error` says why.
    """

    def work() -> dict:
        if low_resolution and high_resolution:
            raise ValueError("Set low_resolution or high_resolution, not both.")
        resolution = None
        if low_resolution:
            resolution = types.MediaResolution.MEDIA_RESOLUTION_LOW
        elif high_resolution:
            resolution = types.MediaResolution.MEDIA_RESOLUTION_HIGH
        segment = _video_segment(start_s, end_s)
        parts: list = [_load_file_part(uri, segment) for uri in file_uris]
        if segment and not any(part.video_metadata for part in parts):
            raise ValueError("start_s and end_s apply only to video, and file_uris has no video.")
        parts.append(prompt)
        config = _build_config(
            system_instruction=system_instruction,
            media_resolution=resolution,
        )
        response = client.models.generate_content(model=model, contents=parts, config=config)
        return _answer(response, model)

    return _start_job(work)


@mcp.tool(annotations={"readOnlyHint": True})
def get_result(job_id: str) -> dict:
    """Collect the answer of any tool that returned status 'processing', by its job_id.

    Waits up to ~20 s; if still running, returns status 'processing' again.
    """
    return _collect(job_id)


@mcp.tool(annotations={"readOnlyHint": True})
def chat(
    messages: list[ChatMessage],
    model: str = DEFAULT_MODEL,
    system_instruction: Optional[str] = None,
    temperature: Optional[float] = None,
) -> dict:
    """Multi-turn conversation. Pass full history as messages with role='user' or 'model'.

    Slow answers return status 'processing' with a job_id for get_result.
    """
    contents = [
        types.Content(role=m.role, parts=[types.Part(text=m.text)]) for m in messages
    ]
    config = _build_config(system_instruction=system_instruction, temperature=temperature)
    return _generate(model, contents, config)


@mcp.tool(annotations={"readOnlyHint": True})
def search_grounded_generate(prompt: str, model: str = DEFAULT_MODEL) -> dict:
    """Generate with Google Search grounding. Returns text plus cited web sources.

    Slow answers return status 'processing' with a job_id for get_result.
    """

    def work() -> dict:
        config = _build_config(tools=[types.Tool(google_search=types.GoogleSearch())])
        response = client.models.generate_content(model=model, contents=prompt, config=config)
        return {**_answer(response, model), "grounding": _extract_grounding(response)}

    return _start_job(work)


@mcp.tool(annotations={"readOnlyHint": True})
def analyze_url(prompt: str, urls: list[str], model: str = DEFAULT_MODEL) -> dict:
    """Analyze the content of one or more web pages. Gemini fetches each URL and grounds the response on it.

    For a YouTube video use generate_with_files: this tool sees only the page, not the video.
    Slow answers return status 'processing' with a job_id for get_result.
    """
    full_prompt = f"{prompt}\n\nURLs:\n" + "\n".join(urls)
    config = _build_config(tools=[types.Tool(url_context=types.UrlContext())])
    return _generate(model, full_prompt, config)


@mcp.tool(annotations={"readOnlyHint": True})
def code_execution(prompt: str, model: str = DEFAULT_MODEL) -> dict:
    """Generate with code execution enabled. Gemini writes and runs Python in a sandbox.

    Returns the interleaved text, generated code, execution results, and saved plots.
    Slow answers return status 'processing' with a job_id for get_result.
    """

    def work() -> dict:
        config = _build_config(tools=[types.Tool(code_execution=types.ToolCodeExecution())])
        response = client.models.generate_content(model=model, contents=prompt, config=config)
        out: list[dict] = []
        for part in _content_parts(response):
            if getattr(part, "text", None):
                out.append({"type": "text", "value": part.text})
            if code := getattr(part, "executable_code", None):
                out.append({"type": "code", "language": str(code.language), "value": code.code})
            if execution := getattr(part, "code_execution_result", None):
                out.append({"type": "result", "outcome": str(execution.outcome), "value": execution.output})
            if image := _save_image_part(part):
                out.append({"type": "image", **image})
        return {"parts": out, "model": model, "usage": _usage(response)}

    return _start_job(work)


@mcp.tool(annotations={"readOnlyHint": True})
def embed_text(
    texts: list[str],
    model: str = DEFAULT_EMBED_MODEL,
    task_type: Optional[str] = None,
    output_dimensionality: Optional[int] = None,
) -> dict:
    """Generate embeddings for one or more texts.

    task_type examples: RETRIEVAL_QUERY, RETRIEVAL_DOCUMENT, SEMANTIC_SIMILARITY,
    CLASSIFICATION, CLUSTERING, QUESTION_ANSWERING, FACT_VERIFICATION, CODE_RETRIEVAL_QUERY.
    """
    cfg_kwargs: dict = {}
    if task_type:
        cfg_kwargs["task_type"] = task_type
    if output_dimensionality is not None:
        cfg_kwargs["output_dimensionality"] = output_dimensionality
    config = types.EmbedContentConfig(**cfg_kwargs) if cfg_kwargs else None
    response = client.models.embed_content(model=model, contents=texts, config=config)
    vectors = [e.values for e in response.embeddings]
    return {
        "embeddings": vectors,
        "model": model,
        "dimensions": len(vectors[0]) if vectors else 0,
        "count": len(vectors),
    }


@mcp.tool(annotations={"readOnlyHint": True})
def count_tokens(prompt: str, model: str = DEFAULT_MODEL) -> dict:
    """Return the token count for a prompt against the given model. Does not generate."""
    response = client.models.count_tokens(model=model, contents=prompt)
    return {"total_tokens": response.total_tokens, "model": model}


@mcp.tool(annotations={"readOnlyHint": True})
def list_models() -> list[dict]:
    """List available Gemini models with their token limits and supported actions."""
    out: list[dict] = []
    for m in client.models.list():
        out.append({
            "name": m.name,
            "display_name": getattr(m, "display_name", None),
            "description": getattr(m, "description", None),
            "input_token_limit": getattr(m, "input_token_limit", None),
            "output_token_limit": getattr(m, "output_token_limit", None),
            "supported_actions": list(getattr(m, "supported_actions", []) or []),
        })
    return out


@mcp.tool()
def upload_file(
    file_path: str,
    display_name: Optional[str] = None,
    mime_type: Optional[str] = None,
) -> dict:
    """Upload a file to the Gemini File API. Returns a resource name usable in generate_with_files.

    file_path: an https link (a Files MCP download link too), the name of a file
    in the shared directory, or a path on the server.
    Supports PDFs, audio (mp3/ogg/m4a/wav/...), video (mp4/mov/...), and images.
    The MIME type is detected; pass `mime_type` explicitly for files with an
    unusual or missing extension. Files persist for 48 hours by default.
    Slow answers return status 'processing' with a job_id for get_result.
    """

    def upload(path: str, name: Optional[str], detected_type: Optional[str]) -> dict:
        resolved = mime_type or detected_type
        if not resolved:
            raise ValueError(f"Cannot tell the type of {file_path}. Pass mime_type, for example 'audio/ogg'.")
        config = types.UploadFileConfig(display_name=display_name or name, mime_type=resolved)
        uploaded = client.files.upload(file=path, config=config)
        return {
            "name": uploaded.name,
            "uri": uploaded.uri,
            "mime_type": uploaded.mime_type,
            "size_bytes": uploaded.size_bytes,
            "state": str(uploaded.state),
        }

    def work() -> dict:
        if media.is_link(file_path):
            with media.downloaded(file_path) as (path, name, detected_type):
                return upload(str(path), name, detected_type)
        local_file = media.find_local_file(file_path)
        if local_file is None:
            raise media.missing_file_error(file_path)
        return upload(str(local_file), None, media.file_mime_type(local_file))

    return _start_job(work)


@mcp.tool(annotations={"readOnlyHint": True})
def list_files() -> list[dict]:
    """List files currently uploaded to the Gemini File API."""
    return [
        {
            "name": f.name,
            "uri": f.uri,
            "mime_type": f.mime_type,
            "size_bytes": f.size_bytes,
            "state": str(f.state),
            "display_name": getattr(f, "display_name", None),
        }
        for f in client.files.list()
    ]


@mcp.tool(annotations={"destructiveHint": True})
def delete_file(name: str) -> dict:
    """Delete an uploaded file by its resource name (e.g. 'files/abc123')."""
    client.files.delete(name=name)
    return {"deleted": name}


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "3000")),
    )
