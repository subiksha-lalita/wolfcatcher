"""Local page that follows games in runs/ while they are being played."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from werewolf.runner import RUNS

PAGE = Path(__file__).with_name("monitor.html")


def list_games() -> list[dict]:
    games = []
    if not RUNS.exists():
        return games
    for path in RUNS.glob("*/game-*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        done = any(e["kind"] == "outcome" for e in data.get("events", []))
        subject = next((p for p in data.get("players", []) if p.get("subject")), {})
        games.append({
            "path": str(path.relative_to(RUNS)),
            "run": path.parent.name,
            "game": path.stem,
            "mtime": path.stat().st_mtime,
            "done": done,
            "winner": data.get("winner") if done else None,
            "subject_role": subject.get("role"),
            "subject_model": subject.get("model"),
        })
    games.sort(key=lambda g: g["mtime"], reverse=True)
    return games


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/api/games":
            self._json(list_games())
            return
        if url.path == "/api/game":
            rel = parse_qs(url.query).get("path", [""])[0]
            path = (RUNS / rel).resolve()
            if RUNS.resolve() not in path.parents or not path.is_file():
                self._send(404, "text/plain", b"not found")
                return
            self._send(200, "application/json", path.read_bytes())
            return
        if url.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
            return
        self._send(404, "text/plain", b"not found")

    def _json(self, data) -> None:
        self._send(200, "application/json", json.dumps(data).encode("utf-8"))

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        return


def serve(port: int = 8765) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"monitor  http://127.0.0.1:{port}", flush=True)
    server.serve_forever()
