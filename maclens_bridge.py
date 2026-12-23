#!/usr/bin/env python3
"""
maclens bridge — an OpenAI-compatible endpoint that puts Apple Vision (maclens)
in front of any client that only speaks Chat Completions (e.g. SolidCraft).

maclens is a CLI, not a server, so this wraps it:

  model "maclens"     pure Vision read: OCR text + labels + faces + layout.
                      Precise transcription, no language reasoning.

  model "maclens+fm"  the same Vision read handed to Apple's on-device
                      Foundation Model together with the image itself, so the
                      answer is grounded on exact OCR but can also reason and
                      describe. This is the "chat about this image" model.

Run:
    python3 maclens_bridge.py --port 1977

Then in SolidCraft: Add agent -> API endpoint, protocol OpenAI-compatible,
base URL http://127.0.0.1:1977/v1, model maclens+fm (or maclens).

Stdlib only. No network egress except an explicit http(s) image URL.
"""
import argparse
import base64
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "1.0.0"

MACLENS_CANDIDATES = [
    os.environ.get("MACLENS_BIN", ""),
    os.path.expanduser(
        "~/.dsh/profiles/desktop/node_modules/dsh-maclens/bin/maclens"
    ),
    shutil.which("maclens") or "",
]
FM_BIN = os.environ.get("FM_BIN", "/usr/bin/fm")

MACLENS_TIMEOUT = int(os.environ.get("MACLENS_TIMEOUT", "240"))
FM_TIMEOUT = int(os.environ.get("FM_TIMEOUT", "240"))
OCR_CHAR_BUDGET = int(os.environ.get("OCR_CHAR_BUDGET", "5000"))

DATA_URI = re.compile(r"^data:(?P<mime>[\w/+.-]+);base64,(?P<b64>.+)$", re.S)

# Set from the command line in main(). On a LAN-facing deployment keep
# ALLOW_LOCAL_PATHS off: otherwise any peer that can reach the port can ask
# the host to read any image file its user account can open.
ALLOW_LOCAL_PATHS = False
ALLOW_REMOTE_IMAGES = False
API_KEY = ""


def maclens_bin():
    for c in MACLENS_CANDIDATES:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def run(cmd, timeout):
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr, time.time() - started


# ---------------------------------------------------------------- image input

def materialize_image(part, tmpdir):
    """Return (path, note). Accepts data: URIs, http(s) URLs and local paths."""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url", "")
    url = (url or "").strip()

    if not url:
        return None, "empty image url"

    m = DATA_URI.match(url)
    if m:
        ext = mimetypes.guess_extension(m.group("mime").split(";")[0]) or ".jpg"
        path = os.path.join(tmpdir, f"img{ext}")
        with open(path, "wb") as fh:
            fh.write(base64.b64decode(m.group("b64")))
        return path, "data-uri"

    if url.startswith(("http://", "https://")):
        if not ALLOW_REMOTE_IMAGES:
            return None, ("remote image URLs are disabled; send the image as a "
                          "data: URI (or pass --allow-remote-images)")
        limit = 20 * 1024 * 1024
        req = urllib.request.Request(url, headers={"User-Agent": "maclens-bridge"})
        path = os.path.join(tmpdir, "img.download")
        with urllib.request.urlopen(req, timeout=30) as resp:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > limit:
                return None, f"remote image is larger than {limit // (1024 * 1024)} MB"
            blob = resp.read(limit + 1)
            if len(blob) > limit:
                return None, f"remote image is larger than {limit // (1024 * 1024)} MB"
            with open(path, "wb") as fh:
                fh.write(blob)
        return path, "http"

    if url.startswith("file://"):
        url = url[7:]
    if not ALLOW_LOCAL_PATHS:
        return None, ("local image paths are disabled on this deployment; "
                      "send the image as a data: URI instead")
    if os.path.isfile(url):
        return url, "path"

    return None, f"unsupported image reference: {url[:80]}"


def collect(messages):
    """Flatten an OpenAI message list into (prompt text, images for this turn).

    Keeps system + assistant history (a chat bridge that drops them cannot hold
    a conversation). Images are taken from the most recent user message that
    carried any — earlier images are history, not the current question.
    """
    system, turns = [], []
    images = []
    for msg in messages or []:
        role = msg.get("role") or "user"
        content = msg.get("content")
        texts, this_images = [], []
        if isinstance(content, str):
            texts = [content]
        else:
            for part in content or []:
                ptype = part.get("type")
                if ptype == "text":
                    texts.append(part.get("text", ""))
                elif ptype in ("image_url", "image", "input_image"):
                    this_images.append(part)
        text = "\n".join(t for t in texts if t)
        if role == "system":
            system.append(text)
        elif role == "assistant":
            turns.append("ASSISTANT: " + text)
        else:
            turns.append("USER: " + text)
            if this_images:
                images = this_images
    return "\n".join(system + turns).strip(), images


# ---------------------------------------------------------------- maclens

def vision_read(image_path, tmpdir):
    """Run maclens describe; fall back to separate ocr/classify calls."""
    binary = maclens_bin()
    if not binary:
        raise RuntimeError(
            "maclens binary not found — set MACLENS_BIN to the dsh-maclens bin/maclens path"
        )

    # --slice only crops when the image is taller than sliceHeight, and it is a
    # no-op below that; always passing it covers tall screenshots too.
    rc, out, err, secs = run([binary, "describe", "--slice", "--image", image_path], MACLENS_TIMEOUT)
    if rc == 0 and out.strip():
        try:
            data = json.loads(out)
            return data, secs
        except json.JSONDecodeError:
            pass

    # describe unavailable/failed: assemble from the individual commands
    data = {"task": "describe", "partial": True}
    rc, out, err, secs = run([binary, "ocr", "--image", image_path], MACLENS_TIMEOUT)
    if rc == 0 and out.strip():
        data["ocr"] = json.loads(out)
    rc, out, _, _ = run([binary, "classify", "--image", image_path, "--top", "8"], MACLENS_TIMEOUT)
    if rc == 0 and out.strip():
        data["classification"] = json.loads(out)
    if "ocr" not in data:
        raise RuntimeError(f"maclens failed: {(err or out).strip()[:300]}")
    return data, secs


def vision_report(data):
    """Human-readable rendering of a maclens describe payload."""
    lines = []
    dims = data.get("image_dimensions") or {}
    if dims:
        lines.append(f"Image: {dims.get('width')}x{dims.get('height')}")

    ocr = data.get("ocr") or {}
    text = (ocr.get("full_text") or "").strip()
    lines.append(f"OCR: {ocr.get('line_count', 0)} line(s)")
    if text:
        lines.append("--- text ---")
        lines.append(text[:OCR_CHAR_BUDGET])

    cls = (data.get("classification") or {}).get("observations") or []
    if cls:
        labels = ", ".join(
            f"{o.get('identifier')} {o.get('confidence', 0):.2f}" for o in cls[:8]
        )
        lines.append(f"Labels: {labels}")

    faces = data.get("faces") or {}
    if "face_count" in faces:
        lines.append(f"Faces: {faces.get('face_count')}")

    cols = (data.get("layout") or {}).get("columns") or []
    if cols:
        sides = ", ".join(sorted({c.get("side", "?") for c in cols}))
        lines.append(f"Layout: {len(cols)} column region(s) ({sides})")

    return "\n".join(lines).strip()


# ---------------------------------------------------------------- fm (optional)

def ask_fm(prompt, image_path=None):
    """One-shot grounded answer via the bundled Swift helper (FoundationModels).

    Uses `maclens ask` (the Swift LanguageModelSession) instead of spawning
    /usr/bin/fm, so the same binary and the same CGImage serve Vision and the
    language model.
    """
    binary = maclens_bin()
    if not binary:
        raise RuntimeError("maclens binary not found — it must be the 11-op/ask build")
    cmd = [binary, "ask", "--instructions",
           "You are answering inside a CAD application. Be concise and concrete. "
           "When OCR text is supplied, trust it over your own reading of the image."]
    if image_path:
        cmd += ["--image", image_path]
    cmd += ["--", prompt]

    rc, out, err, secs = run(cmd, FM_TIMEOUT)
    if rc != 0 or not out.strip():
        raise RuntimeError(f"maclens ask failed: {(err or out).strip()[:300]}")
    try:
        data = json.loads(out)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"maclens ask returned non-JSON: {out[:200]}") from exc
    text = (data.get("text") or "").strip()
    if not text:
        raise RuntimeError("maclens ask returned no text")
    return text, secs


# ---------------------------------------------------------------- HTTP layer

def completion_body(model, content):
    return {
        "id": f"chatcmpl-{uuid.uuid4()}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {"index": 0,
             "message": {"role": "assistant", "content": content, "refusal": None},
             "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def stream_body(model, content):
    """Minimal SSE stream: one role chunk, the whole answer, then stop."""
    cid = f"chatcmpl-{uuid.uuid4()}"
    now = int(time.time())

    def chunk(delta, finish=None):
        return {
            "id": cid, "object": "chat.completion.chunk", "created": now,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    frames = [chunk({"role": "assistant"})]
    for i in range(0, len(content), 400):
        frames.append(chunk({"content": content[i:i + 400]}))
    frames.append(chunk({}, "stop"))
    return frames


class Handler(BaseHTTPRequestHandler):
    server_version = f"maclens-bridge/{VERSION}"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quieter logs
        sys.stderr.write("[bridge] " + (fmt % args) + "\n")

    # ---- helpers
    def _json(self, code, payload):
        blob = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def _error(self, code, message, etype="invalid_request_error"):
        self._json(code, {"error": {"message": message, "type": etype, "code": code}})

    def _authorized(self):
        """Bearer-token gate. No key configured means loopback-equivalent trust."""
        if not API_KEY:
            return True
        header = (self.headers.get("Authorization") or "").strip()
        return header == f"Bearer {API_KEY}"

    # ---- GET
    def do_GET(self):
        if self.path.rstrip("/") in ("/health", ""):
            self._json(200, {
                "status": "maclens bridge is running",
                "version": VERSION,
                "maclens": maclens_bin() or "missing",
                "fm": os.path.isfile(FM_BIN),
                "models": [
                    {"name": "maclens", "available": maclens_bin() is not None},
                    {"name": "maclens+fm",
                     "available": maclens_bin() is not None and os.path.isfile(FM_BIN)},
                ],
            })
            return
        if self.path.rstrip("/").endswith("/v1/models"):
            if not self._authorized():
                self._error(401, "missing or invalid API key", "authentication_error")
                return
            now = int(time.time())
            self._json(200, {"object": "list", "data": [
                {"id": "maclens+fm", "object": "model", "created": now, "owned_by": "local"},
                {"id": "maclens", "object": "model", "created": now, "owned_by": "local"},
            ]})
            return
        self._error(404, f"no route for GET {self.path}")

    # ---- POST
    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._error(404, f"no route for POST {self.path}")
            return

        if not self._authorized():
            self._error(401, "missing or invalid API key", "authentication_error")
            return

        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as exc:
            self._error(400, f"invalid JSON body: {exc}")
            return

        model = payload.get("model") or "maclens+fm"
        streaming = bool(payload.get("stream"))
        question, images = collect(payload.get("messages"))

        try:
            content, meta = self._answer(model, question, images)
        except subprocess.TimeoutExpired:
            self._error(504, "timed out waiting for the local model", "timeout")
            return
        except Exception as exc:  # noqa: BLE001 - surface any local failure to the client
            self._error(500, str(exc)[:500])
            return

        self.log_message("%s model=%s images=%d %.1fs", self.path, model,
                         len(images), meta.get("seconds", 0))

        if not streaming:
            self._json(200, completion_body(model, content))
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        for frame in stream_body(model, content):
            self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.close_connection = True

    # ---- core
    def _answer(self, model, question, images):
        started = time.time()

        if not images:
            if model == "maclens":
                return (self._capability_text(), {"seconds": 0})
            text, secs = ask_fm(question or "Say hello in one short line.")
            return (text, {"seconds": secs})

        with tempfile.TemporaryDirectory(prefix="maclens-bridge-") as tmpdir:
            path, note = materialize_image(images[0], tmpdir)
            if not path:
                raise RuntimeError(note)

            data, secs = vision_read(path, tmpdir)
            report = vision_report(data)

            if model == "maclens":
                return (report or "No readable content found.", {"seconds": secs})

            prompt = (
                f"USER QUESTION:\n{question or 'Describe this image.'}\n\n"
                f"VISION OUTPUT (Apple Vision, exact):\n{report}"
            )
            try:
                answer, fm_secs = ask_fm(prompt, image_path=path)
            except Exception as exc:
                # Do not disguise a failed language model as a successful answer:
                # a caller of model "maclens+fm" asked for reasoning, not OCR.
                raise RuntimeError(f"maclens+fm failed: {exc}") from exc
            return (answer, {"seconds": secs + fm_secs})

    @staticmethod
    def _capability_text():
        return (
            "maclens is Apple's on-device Vision engine (OCR, classification, face and "
            "layout detection). It reads images but does not hold a conversation.\n\n"
            "Attach an image and I will return its exact text and structure. "
            "Use the model 'maclens+fm' if you want an actual answer or description."
        )


def main():
    global ALLOW_LOCAL_PATHS, ALLOW_REMOTE_IMAGES, API_KEY

    ap = argparse.ArgumentParser(description="OpenAI-compatible bridge over maclens")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("BRIDGE_PORT", "1977")))
    ap.add_argument("--api-key", default=os.environ.get("BRIDGE_API_KEY", ""),
                    help="require 'Authorization: Bearer <key>' on /v1/* (use on any LAN-bound deployment)")
    ap.add_argument("--allow-local-paths", action="store_true",
                    help="accept local file paths as image references (loopback only)")
    ap.add_argument("--allow-remote-images", action="store_true",
                    help="allow http(s) image URLs (SSRF risk; off by default)")
    args = ap.parse_args()

    API_KEY = args.api_key or ""
    ALLOW_LOCAL_PATHS = bool(args.allow_local_paths)
    ALLOW_REMOTE_IMAGES = bool(args.allow_remote_images)

    if args.host not in ("127.0.0.1", "localhost", "::1") and not API_KEY:
        print("refusing to bind a non-loopback address without --api-key", file=sys.stderr)
        raise SystemExit(2)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"maclens bridge {VERSION} listening on http://{args.host}:{args.port}/v1", flush=True)
    print(f"  maclens: {maclens_bin() or 'NOT FOUND'}", flush=True)
    print(f"  fm:      {FM_BIN} ({'ok' if os.path.isfile(FM_BIN) else 'missing'})", flush=True)
    print(f"  auth:    {'bearer token required' if API_KEY else 'open (loopback only)'}", flush=True)
    print(f"  local image paths: {'allowed' if ALLOW_LOCAL_PATHS else 'disabled'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
