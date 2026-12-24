# Gemini MCP

A Dockerized, HTTP-streamable [MCP](https://modelcontextprotocol.io) server that exposes the Google Gemini API as tools any MCP client (Claude Code, Claude Desktop, Cursor, etc.) can call.

## Tools

| Tool | Purpose |
|---|---|
| `generate_text` | Text generation with optional system instruction, temperature, max tokens, thinking budget |
| `generate_with_images` | Multimodal generation from https links, shared file names, paths or base64 images |
| `generate_with_files` | Multimodal generation from public YouTube links and File API URIs (PDF, audio, video); explains refusals such as RECITATION |
| `get_result` | Collect the answer of a tool that returned `processing` + `job_id` after ~20 s |
| `chat` | Multi-turn conversation with caller-supplied history |
| `search_grounded_generate` | Generation grounded in live Google Search results, with citations |
| `analyze_url` | Generation grounded in the contents of one or more web pages (for YouTube videos use `generate_with_files`) |
| `code_execution` | Generation with Python sandbox — Gemini writes and runs code |
| `embed_text` | Embeddings via `gemini-embedding-001` (configurable) |
| `count_tokens` | Token count for a prompt against a given model |
| `list_models` | List available Gemini models and their limits |
| `upload_file` | Upload a file to the Gemini File API from an https link, a shared file name or a path |
| `list_files` | List uploaded files |
| `delete_file` | Delete an uploaded file |

### YouTube videos

Pass the link of a public YouTube video to `generate_with_files`. An upload is not necessary. The forms `watch`, `youtu.be`, `shorts`, `live` and `embed` work.

```json
{
  "prompt": "Transcribe this part.",
  "file_uris": ["https://www.youtube.com/watch?v=jNQXAC9IVRw"],
  "start_s": 0,
  "end_s": 15,
  "low_resolution": true
}
```

- `start_s` and `end_s` select a part of each video, in seconds. They also apply to uploaded videos.
- `low_resolution` forces the low media resolution, approximately 90 tokens for each second of video. Measured on 2026-12-22 with `gemini-2.5-flash`, `gemini-3.7-flash`, `gemini-3.8-flash` and `gemini-pro-latest`: the default resolution has the same cost, and the high resolution uses approximately 290.
- `high_resolution` uses approximately 290 tokens for each second of video. Use it for small on-screen text.
- Gemini accepts only public videos. The free tier has a limit of 8 hours of YouTube video each day.

### Files and images

- `upload_file` and `generate_with_images` accept an https link, the name of a file in `GEMINI_SHARED_DIR`, or a path in the container.
- The type of an image or a PDF comes from its content, so links that send `application/octet-stream` work.
- Links must use https and must go to a public address. The server refuses internal addresses and larger files than `GEMINI_MAX_DOWNLOAD_BYTES`.
- Images that Gemini returns are saved to `GEMINI_SHARED_DIR` as `gemini-<id>.png` (or `.jpg`). The answer lists them in `images`.

## Quick start

Requires Docker and a Gemini API key (https://aistudio.google.com/apikey).

### Run the pre-built image

A public multi-arch image (`linux/amd64`, `linux/arm64`) is published to GitHub Container Registry on every push to `main`:

```bash
docker run --rm \
  -e GEMINI_API_KEY=your-key-here \
  -p 3000:3000 \
  ghcr.io/askarzh/genai-mcp:latest
```

Available tags:

| Tag | What it tracks |
|---|---|
| `latest` | Tip of `main` |
| `main` | Tip of `main` (alias) |
| `sha-<short>` | A specific commit |
| `vX.Y.Z`, `vX.Y` | Released versions (when tagged in git) |

### Or build from source

```bash
git clone https://github.com/askarzh/genai-mcp.git
cd genai-mcp
cp .env.example .env
# edit .env: set GEMINI_API_KEY
docker compose up --build
```

Server listens at `http://localhost:3000/mcp` in both cases.

### Environment variables

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | From Google AI Studio |
| `GEMINI_DEFAULT_MODEL` | `gemini-2.5-flash` | Default model for generation tools |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Default model for `embed_text` |
| `GEMINI_SHARED_DIR` | `/shared` | Directory for shared input files and for returned images; the container user must be able to write to it |
| `GEMINI_MAX_DOWNLOAD_BYTES` | `104857600` | Size limit for a file from a link (100 MiB) |
| `GEMINI_JOB_WAIT_SECONDS` | `20` | Time before a slow tool returns `processing` + `job_id` |
| `PORT` | `3000` | Host port for the streamable HTTP endpoint |

## Connect to Claude

**Claude Code:**

```bash
claude mcp add --transport http gemini http://localhost:3000/mcp
```

**Claude Desktop / Claude.ai:** Settings → Connectors → Add custom connector → paste `http://localhost:3000/mcp`.

## Verify

Smoke-test with the MCP Inspector:

```bash
npx @modelcontextprotocol/inspector --cli http://localhost:3000/mcp \
  --transport http --method tools/list
```

Call a tool:

```bash
npx @modelcontextprotocol/inspector --cli http://localhost:3000/mcp \
  --transport http --method tools/call \
  --tool-name generate_text --tool-arg prompt="Say hi in one word."
```

## Run without Docker

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...
python server.py
```

## Deployment notes

- Container speaks **plain HTTP**. For anything beyond localhost, front it with a reverse proxy (Caddy, nginx, Traefik) terminating TLS.
- There is **no built-in auth** on `/mcp`. If you expose this publicly, add bearer auth at the proxy and treat the Gemini API key as a secret, not as access control.
- Healthcheck is a TCP probe on the listen port, not an MCP handshake — good enough for `docker compose` restart policies.
- File uploads (`upload_file`) read from the container filesystem. Mount the host directory you want to upload from:

  ```yaml
  volumes:
    - ./uploads:/app/uploads:ro
  ```

## License

MIT. See [LICENSE](LICENSE).
