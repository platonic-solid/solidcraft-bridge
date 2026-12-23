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

- `/v1/models` — lists `maclens` and `maclens+fm`
- `/v1/chat/completions` — messages, optional `stream: true` (SSE)
- `GET /health` — liveness + which binaries resolved

### Point a client at it

SolidCraft: *Add agent → API endpoint → OpenAI-compatible* →
`http://127.0.0.1:1977/v1`, model `maclens+fm` (or `maclens`).
Any other OpenAI-compatible agent works the same way.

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

- The response is built after Vision (+ FM) finishes; **`stream: true` is SSE-shaped
  but not incremental** (the full answer is chunked after it completes).
- `maclens` is a CV toolkit, not a chat model: with no image it returns a capability note.
- `maclens+fm` **fails with HTTP 500** if the language model fails — it will not
  silently answer with raw OCR.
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
