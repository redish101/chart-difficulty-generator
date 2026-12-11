"""Local web UI: serves web/dist and a small JSON API on one port.

POST /api/predict  body = chart JSON  ->  predicted difficulty
GET  /api/health   -> model metrics

No third-party dependencies: stdlib http.server only, so it runs in the same
conda environment as training.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from predictor import Predictor  # noqa: E402

WEB = os.path.join(ROOT, "web", "dist")
MAX_BODY = 64 * 1024 * 1024
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".json": "application/json; charset=utf-8",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


def load_metrics() -> dict:
    path = os.path.join(ROOT, "artifacts", "metrics.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


class Handler(BaseHTTPRequestHandler):
    predictor: Predictor | None = None
    metrics: dict = {}
    server_version = "chart-difficulty/1.0"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        cache = "no-store" if (ctype.startswith("application/json") or ctype.startswith("text/html")) else "public, max-age=300"
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            self._json(200, {
                "metrics": self.metrics,
                "stack": "Transformer ×3 + GBDT ×2 + Ridge",
            })
            return
        if path in ("/", "/index.html"):
            path = "/index.html"
        target = os.path.normpath(os.path.join(WEB, path.lstrip("/")))
        if not target.startswith(WEB) or not os.path.isfile(target):
            self._json(404, {"error": "not found"})
            return
        with open(target, "rb") as f:
            body = f.read()
        ext = os.path.splitext(target)[1]
        self._send(200, body, CONTENT_TYPES.get(ext, "application/octet-stream"))

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/api/predict":
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            self._json(413, {"error": "请求体为空或过大"})
            return
        raw = self.rfile.read(length)
        try:
            chart = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": "不是合法的 JSON 文件"})
            return
        if not isinstance(chart, dict) or "judgeLineList" not in chart:
            self._json(400, {"error": "缺少 judgeLineList 字段，这可能不是 Phigros 谱面"})
            return
        started = time.time()
        try:
            result = self.predictor.predict(chart)
        except Exception as exc:  # noqa: BLE001 - report any failure to the UI
            self._json(400, {"error": f"推理失败：{exc}"})
            return
        result["elapsed_ms"] = int((time.time() - started) * 1000)
        self._json(200, result)

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        sys.stderr.write("[web] " + fmt % args + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the chart difficulty web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cpu", help="cpu or mps")
    args = ap.parse_args()

    if not os.path.isdir(WEB):
        sys.exit("web/dist is missing; run `npm install && npm run build` inside web/")
    t = time.time()
    Handler.predictor = Predictor(device=args.device)
    Handler.metrics = load_metrics()
    print(f"model loaded in {time.time() - t:.1f}s", flush=True)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
