"""Decoupled strictly read-only HTTP server exposing runs/v4 JSON telemetry and static viewer."""

from __future__ import annotations

import json
import sqlite3
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

STATIC_DIR = Path(__file__).resolve().parent / "static"


def list_runs(runs_root: Path) -> list[dict[str, Any]]:
    if not runs_root.exists():
        return []
    out = []
    for entry in sorted(runs_root.iterdir()):
        if not entry.is_dir():
            continue
        gates = sorted(p.name for p in entry.glob("gate*_summary.json"))
        has_db = (entry / "run.sqlite3").exists()
        out.append({"id": entry.name, "gates": gates, "has_db": has_db})
    return out


def read_run_summary(runs_root: Path, run_id: str) -> dict[str, Any] | None:
    rdir = (runs_root / run_id).resolve()
    if not str(rdir).startswith(str(runs_root.resolve())) or not rdir.is_dir():
        return None
    gates: dict[str, Any] = {}
    for p in sorted(rdir.glob("gate*_summary.json")):
        gates[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    generations: list[dict[str, Any]] = []
    db_path = rdir / "run.sqlite3"
    if db_path.exists():
        db = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
        try:
            rows = db.execute(
                "SELECT seed_idx, generation, summary FROM generations ORDER BY seed_idx, generation"
            ).fetchall()
            for s_idx, gen, raw in rows:
                d = json.loads(raw)
                d["seed_idx"] = s_idx
                d["generation"] = gen
                generations.append(d)
        finally:
            db.close()
    config = json.loads((rdir / "config.json").read_text(encoding="utf-8")) if (rdir / "config.json").exists() else {}
    return {"id": run_id, "config": config, "gates": gates, "generations": generations}


class ExplorerHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, runs_root: Path, **kwargs) -> None:
        self.runs_root = runs_root
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = unquote(self.path.split("?", 1)[0])
        if path == "/api/runs":
            self._send_json(HTTPStatus.OK, {"runs": list_runs(self.runs_root)})
            return
        if path.startswith("/api/runs/") and path.endswith("/summary"):
            parts = path.strip("/").split("/")
            if len(parts) == 4:
                data = read_run_summary(self.runs_root, parts[2])
                if data is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"})
                else:
                    self._send_json(HTTPStatus.OK, data)
                return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()


def create_server(runs_root: str | Path = "runs/v4", host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    root = Path(runs_root).resolve()
    handler = partial(ExplorerHandler, runs_root=root)
    return ThreadingHTTPServer((host, int(port)), handler)


def serve_explorer(runs_root: str | Path = "runs/v4", host: str = "127.0.0.1", port: int = 8765) -> None:
    srv = create_server(runs_root=runs_root, host=host, port=port)
    print(f"Temper v4 Explorer serving {Path(runs_root).resolve()} at http://{host}:{srv.server_address[1]}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
