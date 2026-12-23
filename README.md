# solidcraft-bridge — local Apple Vision behind an OpenAI-compatible URL

An **OpenAI Chat Completions compatible** HTTP bridge around Apple's on-device Vision
framework (and Foundation Models). Point any OpenAI-compatible client at it and let
the Mac read the image locally — **no cloud tokens, no API key, no upload**.

Used by SolidCraft's "Add agent → API endpoint" and by the `visual_review` DSH tool.

| model | what you get |
|---|---|
| `maclens` | Apple Vision read: OCR text, labels, faces, layout. Deterministic, fast. |
| `maclens+fm` | the same Vision read, plus Apple's on-device Foundation Model answering **with the image itself** (grounded on the exact OCR). |

## Why

An image sent to a cloud model costs thousands of tokens. Vision's OCR, labels, faces
and layout are free and deterministic; when text alone is enough, nothing needs to
leave the machine at all. Only pass upstream the text you actually need.

## Run

```sh
# needs: macOS 27, the `maclens` binary (11 ops + ask) from dsh-localai / dsh-maclens,
# and /usr/bin/fm for the language model path
python3 maclens_bridge.py --port 1977
```

`solidcraft-bridge` reads `BRIDGE_API_KEY` from the environment (or `--api-key`).
When set, every `/v1/*` request must send `Authorization: Bearer <key>`.

To keep the key out of the process list / environment, pass `--api-key-file PATH`
(or set `BRIDGE_API_KEY_FILE`). The file is read and whitespace-stripped; an
unreadable or empty file fails loudly at startup. Mode **0600** is recommended — a
file readable by group/others prints a warning to stderr but still works.
`--api-key` and `--api-key-file` are mutually exclusive; a key file takes
precedence over `BRIDGE_API_KEY`.

- `/v1/models` — lists `maclens` and `maclens+fm`
- `/v1/chat/completions` — messages, optional `stream: true` (SSE, incremental for `maclens+fm`)
- `GET /health` — liveness + which binaries resolved

### Point a client at it

SolidCraft: *Add agent → API endpoint → OpenAI-compatible* →
`http://127.0.0.1:1977/v1`, model `maclens+fm` (or `maclens`).
Any other OpenAI-compatible agent works the same way.

### Streaming

With `"stream": true` the bridge sends `Content-Type: text/event-stream` headers and
an assistant role chunk immediately, then forwards tokens as they are generated:

- **`maclens+fm`** — spawns `maclens ask --stream` (NDJSON deltas) and relays each
  delta as an OpenAI `chat.completion.chunk` as soon as it arrives, then a
  `finish_reason: "stop"` chunk and `data: [DONE]`. The Vision read still happens
  before the LLM prompt is built, so the first token arrives after Vision finishes.
  Text-only requests stream the same way (`streamResponse(to:)`).
- **`maclens`** — pure Vision has no token generation. Its finished report is sent
  as one or more ordinary content chunks (not incremental) and then stop/`[DONE]`.
- **Streaming failures** — after the 200 headers have been sent, an upstream error
  becomes an SSE error frame followed by `data: [DONE]`:
  `data: {"error":{"message":"...","type":"upstream_error"}}`. It never emits a
  successful `finish_reason: "stop"`. Errors before the headers (auth, bad model,
  bad JSON) keep normal HTTP status codes.
- **Concurrency** — at most `FM_CONCURRENCY` (default **1**) Foundation Models calls
  run at once; other FM requests wait for a slot. Vision calls are not limited.
  Setting it higher on a small machine risks memory pressure and slower answers.

## Safety defaults

- Binds **127.0.0.1** by default; refuses a non-loopback host without a key.
- **`--allow-local-paths`** is off: a client cannot ask the Mac to read arbitrary
  files. Send a `data:` URI instead.
- **`--allow-remote-images`** is off: remote image URLs would make the bridge fetch
  arbitrary hosts (SSRF). Turn it on only when you trust the client.
- 20 MB image cap.
- Uses the `maclens` binary path from `MACLENS_BIN`, the dsh-maclens profile install,
  or `PATH` (`--binary` is not a flag; set `MACLENS_BIN`).

## Notes / limits

- For `maclens+fm`, `stream: true` is truly incremental once generation starts (the
  Vision phase still completes before the LLM prompt is built). `maclens` streaming
  is SSE-shaped delivery of a completed report, not token generation.
- `maclens` is a CV toolkit, not a chat model: with no image it returns a capability note.
- `maclens+fm` **fails with HTTP 500** if the language model fails — it will not
  silently answer with raw OCR. In a stream, the same failure is an SSE error frame.
- `FM_CONCURRENCY` (default 1) bounds in-flight Foundation Models generations;
  extra requests wait (there is no queue timeout).
- Foundation Models context is ~4,096 tokens; the OCR report is capped (default 5000
  chars — lower it with `OCR_CHAR_BUDGET` for CJK).
- One image is analysed (the most recent user image); system + assistant history is
  preserved in the prompt.
- `maclens` requires macOS 26+ (Vision); `maclens+fm` needs the `ask` subcommand
  (FoundationModels, macOS 27).

## Source

- `maclens_bridge.py` — this bridge (stdlib only).
- `maclens` — https://github.com/platonic-solid/dsh-localai (bundled `bin/maclens`, `swift/`)
- Vision + Foundation Models docs: https://developer.apple.com/documentation/vision
