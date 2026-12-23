# Changelog

## 1.1.0 — 2026-12-22

- **True streaming (audit B4).** `stream: true` on `maclens+fm` now spawns
  `maclens ask --stream` and relays each NDJSON delta as an OpenAI
  `chat.completion.chunk` as it arrives, instead of chunking a completed answer.
  The role chunk is sent immediately; Vision still runs before the FM prompt is
  built. Streaming failures after the 200 headers become an SSE error frame
  (`{"error":{"message":"...","type":"upstream_error"}}`) followed by
  `data: [DONE]`, never a fake `finish_reason: "stop"`.
- **Bounded Foundation Models concurrency.** A module-level semaphore
  (`FM_CONCURRENCY`, default 1) limits in-flight FM generations (streaming and
  non-streaming); Vision calls are not limited. Waiting threads release the slot
  on every exit path, including client disconnect.
- **`--api-key-file PATH`** (or `BRIDGE_API_KEY_FILE`) reads the bearer key from a
  file with whitespace stripped. Unreadable/empty files fail loudly; a group/other
  readable file warns but still works. Mutually exclusive with `--api-key`.
- Unknown `model` values now get HTTP 400 instead of silently taking the
  `maclens+fm` code path.
- `maclens ask --stream` binary: NDJSON deltas (`{"event":"delta","text":...}`),
  a final `{"event":"done","task":"ask","text":...,"seconds":...}`, and
  `{"error":"..."}` + exit 1 on failure (same 11-op binary otherwise).
- Version bumped to 1.1.0.
