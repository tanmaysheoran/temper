"""Loopback-only research dashboard. All panels read the same live simulator."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import numpy as np

from .model import DEFAULT_GENOME, Hybrid, Room

WEB = Path(__file__).with_name("web")
PROJECT = Path(__file__).resolve().parents[1]
LIMIT = 4096
FIELDS = {
    "sensory": ("Sensory neurons", 8, 64, 1),
    "recurrent": ("Recurrent neurons", 8, 192, 1),
    "value": ("Value neurons", 2, 32, 1),
    "motor": ("Motor neurons", 5, 40, 1),
    "density": ("Connection density", .01, .8, .01),
    "recurrent_density": ("Recurrent density", .01, .8, .01),
    "strength": ("Initial synaptic strength", .01, 3, .01),
    "plasticity": ("Plasticity rate", 0, 1, .001),
    "memory_capacity": ("Associative neurons", 8, 256, 1),
    "memory_decay": ("Memory decay", 0, 1, .0001),
    "threshold": ("Firing threshold", .1, 3, .01),
    "exc_fraction": ("Excitatory fraction", .1, 1, .01),
    "exploration": ("Exploration rate", 0, 1, .01),
}


def plain(x):
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def number(x, lo, hi, integer=False):
    v = float(x)
    if not math.isfinite(v) or not lo <= v <= hi or (integer and not v.is_integer()):
        raise ValueError(f"Expected a number between {lo} and {hi}")
    return int(v) if integer else v


class Lab:
    def __init__(self, runs, seed=42, start_worker=True):
        self.runs = Path(runs).resolve()
        self.cv = threading.Condition(threading.RLock())
        self.running = self.closed = False
        self.speed = 2
        self.process = None
        self.search_log = None
        self.seed = seed
        self.checkpoint = ""
        self.error = ""
        self.initialize(dict(DEFAULT_GENOME), seed)
        if start_worker:
            threading.Thread(target=self.clock, daemon=True).start()

    def initialize(self, genome, seed, weights=None, checkpoint=""):
        room = Room(seed)
        agent = Hybrid(genome, seed, n_actions=5)
        if weights is not None:
            agent.restore(weights)
        self.room, self.agent, self.genome, self.seed = room, agent, genome, seed
        self.running = False
        self.t = 0
        self.checkpoint = checkpoint
        self.error = ""
        self.history = deque([self.sample(None, None)], maxlen=256)
        self.events = deque(maxlen=24)
        self.live_id = uuid4().hex
        self.journal = None

    def sample(self, a, r):
        return {"t": self.t, "temperature": float(self.room.temp),
                "discomfort": (float(self.room.obs[0]) - 24.) ** 2, "action": a, "reward": r}

    def archive_state(self, name):
        dest = self.journal / (name + ".npz")
        tmp = dest.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **self.agent.state())
        tmp.replace(dest)

    def ensure_journal(self):
        if self.journal is not None:
            return
        folder = self.runs / "_interactive" / self.live_id
        folder.mkdir(parents=True, exist_ok=False)
        self.journal = folder
        self.archive_state("initial")
        with closing(sqlite3.connect(folder / "session.sqlite")) as db, db:
            db.execute("CREATE TABLE meta(seed INTEGER, genome TEXT, checkpoint TEXT, initial_obs TEXT, utc TEXT)")
            db.execute("INSERT INTO meta VALUES(?,?,?,?,?)", (self.seed, json.dumps(plain(self.genome)),
                       self.checkpoint, json.dumps(plain(self.room.obs)), datetime.now(timezone.utc).isoformat()))
            db.execute("CREATE TABLE steps(t INTEGER PRIMARY KEY, data TEXT, obs TEXT, devices TEXT, event TEXT, circuit_stats TEXT)")

    def advance(self):
        if self.t >= LIMIT:
            raise ValueError(f"Session reached its {LIMIT} interaction budget")
        self.ensure_journal()
        obs = self.room.obs.copy()
        action = int(self.agent.choose(obs))
        after, reward = self.room.step(action)
        self.agent.observe(obs, action, after, reward)
        self.t += 1
        point = self.sample(action, float(reward))
        event = plain(self.agent.last_event)
        self.history.append(point)
        self.events.appendleft({"t": self.t, "action": action, "event": event})
        self.archive_state("latest")
        with closing(sqlite3.connect(self.journal / "session.sqlite")) as db, db:
            db.execute("INSERT INTO steps VALUES(?,?,?,?,?,?)",
                       (self.t, json.dumps(point), json.dumps(plain(after)), json.dumps(plain(self.room.devices)),
                        json.dumps(event), json.dumps(plain(self.agent.circuit.stats))))
        if self.t >= LIMIT:
            self.running = False

    def clock(self):
        with self.cv:
            while not self.closed:
                if not self.running:
                    self.cv.wait()
                    continue
                self.cv.wait(1. / self.speed)
                if self.running and not self.closed:
                    try:
                        self.advance()
                    except Exception as exc:
                        self.running = False
                        self.error = str(exc)

    def close(self):
        with self.cv:
            self.closed = True
            self.running = False
            self.cv.notify_all()

    def frame(self):
        with self.cv:
            return plain(dict(seed=self.seed, step=self.t, limit=LIMIT, speed=self.speed, running=self.running,
                        session=self.live_id, checkpoint=self.checkpoint, error=self.error,
                        current=self.history[-1], devices=self.room.devices, obs=self.room.obs,
                        network=self.agent.circuit.detail(), stats=self.agent.circuit.stats,
                        history=list(self.history), events=list(self.events), genome=self.genome,
                        fields=FIELDS))

    def available_runs(self):
        return sorted((p.parent.name for p in self.runs.glob("*/study.sqlite")), reverse=True)

    def archive(self, run=None):
        options = self.available_runs()
        if run and run not in options:
            raise ValueError("Unknown study")
        run = run or (options[0] if options else None)
        data = {"runs": options, "run": run, "generations": [], "models": [], "checkpoints": []}
        if self.process:
            data["search_status"] = self.process.poll()
            data["search_pid"] = self.process.pid
            data["search_log"] = str(self.search_log)
        if not run:
            return data
        folder = self.runs / run
        data["checkpoints"] = sorted(p.name for p in (folder / "checkpoints").glob("gen_*.json"))
        with closing(sqlite3.connect((folder / "study.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "generations" in tables:
                data["generations"] = [dict(r) for r in db.execute(
                    "SELECT gen,mean,best,worst,variance,diversity FROM generations ORDER BY gen")]
            if "episodes" in tables:
                data["models"] = self.comparisons(db)
        return data

    @staticmethod
    def comparisons(db):
        groups = {}
        for row in db.execute("SELECT phase,experiment,model,metrics FROM episodes"):
            metric = json.loads(row["metrics"])
            key = (row["phase"], row["experiment"], row["model"])
            group = groups.setdefault(key, {"n": 0, "sum": 0., "valid": 0})
            group["n"] += 1
            val = metric.get("success") if "success" in metric else metric.get("accuracy")
            if val is not None:
                group["sum"] += float(val)
                group["valid"] += 1
        return [{"phase": p, "experiment": x, "model": m, "episodes": v["n"],
                 "success": v["sum"]/v["valid"] if v["valid"] else None}
                for (p, x, m), v in sorted(groups.items())]

    def control(self, name, body):
        with self.cv:
            if name == "step":
                self.running = False
                self.advance()
            elif name == "run":
                if self.t >= LIMIT:
                    raise ValueError("Reset the session to start another interaction budget")
                self.running = True
            elif name == "pause":
                self.running = False
            elif name == "speed":
                self.speed = number(body["speed"], .25, 20.)
            elif name == "reset":
                seed = number(body.get("seed", self.seed), 0, 2**31-1, True)
                edited = {}
                for k, v in body.get("genome", {}).items():
                    if k not in FIELDS or k not in self.genome:
                        raise ValueError("Unknown genome field")
                    _, lo, hi, step = FIELDS[k]
                    edited[k] = number(v, lo, hi, step == 1)
                self.initialize({**self.genome, **edited}, seed)
            elif name == "load":
                study = self.archive(body["run"])
                checkpoint = body["checkpoint"]
                if checkpoint not in study["checkpoints"]:
                    raise ValueError("Unknown checkpoint")
                folder = self.runs / study["run"]
                ck = json.loads((folder / "checkpoints" / checkpoint).read_text())
                path = (folder / ck["best_state"]).resolve()
                if not path.is_relative_to(folder):
                    raise ValueError("State path lies outside the selected run")
                with np.load(path, allow_pickle=False) as pack:
                    self.initialize(ck["best_genome"], self.seed, dict(pack), study["run"] + "/" + checkpoint)
            elif name == "search":
                if self.process and self.process.poll() is None:
                    raise ValueError("An evolutionary search is running")
                pop = number(body["population"], 2, 128, True)
                rate = number(body["mutation"], 0., 1.)
                gens = number(body["generations"], 1, 200, True)
                self.search_log = self.runs / "_interactive" / ("search-" + uuid4().hex + ".log")
                self.search_log.parent.mkdir(parents=True, exist_ok=True)
                with self.search_log.open("x") as log:
                    self.process = subprocess.Popen(
                        [sys.executable, "-m", "ng.run", "--population", str(pop),
                         "--mutation", str(rate), "--generations", str(gens), "--search-only"],
                        cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
                return {"pid": self.process.pid, "log": str(self.search_log)}
            else:
                raise ValueError("Unknown control")
            self.cv.notify_all()
            return self.frame()


class Handler(BaseHTTPRequestHandler):
    server_version = "NeuroGenesis/1"

    def send(self, code, content, mime="application/json"):
        if mime == "application/json":
            content = json.dumps(plain(content), allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        path = urlparse(self.path)
        try:
            if path.path == "/api/state":
                self.send(200, self.server.lab.frame())
            elif path.path == "/api/archive":
                self.send(200, self.server.lab.archive(parse_qs(path.query).get("run", [None])[0]))
            elif path.path == "/report" or path.path == "/report/":
                report_html = self.server.reports / "final_report.html"
                if not report_html.exists():
                    self.send(404, {"error": "Report not generated yet"})
                    return
                raw = report_html.read_text(encoding="utf-8")
                bar = (
                    '<div style="position:sticky;top:0;z-index:10;background:#fbfcf9;border-bottom:1px solid #d6ded5;'
                    'padding:10px 20px;display:flex;gap:14px;flex-wrap:wrap;align-items:center;font:14px/1.2 system-ui,sans-serif">'
                    '<a href="/" style="font-weight:700;color:#0c4446;text-decoration:none">&larr; Interactive Dashboard</a>'
                    '<span style="color:#8a9b95">|</span>'
                    '<a href="/report/final_report.pdf">Download PDF</a>'
                    '<a href="/report/final_report.md">Markdown</a>'
                    '<a href="/report/experiment_summary.csv">Experiment CSV</a>'
                    '<a href="/report/generation_summary.csv">Generation CSV</a>'
                    '<a href="/report/best_architecture.json">Best Architecture JSON</a>'
                    '</div>'
                )
                self.send(200, raw.replace("<body>", "<body>" + bar, 1).encode("utf-8"), "text/html; charset=utf-8")
            elif path.path.startswith("/report/"):
                rel = path.path[len("/report/"):]
                target = (self.server.reports / rel).resolve()
                if not target.is_relative_to(self.server.reports) or not target.is_file():
                    self.send(404, {"error": "Unknown report artifact"})
                    return
                mime = {
                    ".html": "text/html; charset=utf-8",
                    ".pdf": "application/pdf",
                    ".md": "text/markdown; charset=utf-8",
                    ".csv": "text/csv; charset=utf-8",
                    ".json": "application/json; charset=utf-8",
                    ".png": "image/png",
                }.get(target.suffix.lower(), "application/octet-stream")
                self.send(200, target.read_bytes(), mime)
            elif path.path in {"/", "/app.js", "/lab.css", "/mark.svg"}:
                name, mime = {
                    "/": ("index.html", "text/html; charset=utf-8"),
                    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                    "/lab.css": ("lab.css", "text/css; charset=utf-8"),
                    "/mark.svg": ("mark.svg", "image/svg+xml"),
                }[path.path]
                self.send(200, (WEB/name).read_bytes(), mime)
            else:
                self.send(404, {"error": "Unknown resource"})
        except ValueError as exc:
            self.send(400, {"error": str(exc)})
        except Exception as exc:
            self.send(500, {"error": str(exc)})

    def do_POST(self):
        try:
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                raise ValueError("Request origin differs from this local dashboard")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Send a JSON control request")
            size = number(self.headers.get("Content-Length", 0), 0, 8192, True)
            body = json.loads(self.rfile.read(size) or b"{}")
            if not isinstance(body, dict) or not self.path.startswith("/api/"):
                raise ValueError("Invalid request")
            self.send(200, self.server.lab.control(self.path[5:], body))
        except (ValueError, KeyError, TypeError) as exc:
            self.send(400, {"error": str(exc)})
        except Exception as exc:
            self.send(500, {"error": str(exc)})

    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=Path, default=PROJECT / "runs")
    parser.add_argument("--reports", type=Path, default=PROJECT / "reports")
    args = parser.parse_args()
    lab = Lab(args.runs, args.seed)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.lab = lab
        server.reports = args.reports.resolve()
        print(f"NeuroGenesis dashboard at http://{args.host}:{server.server_port}/", flush=True)
        print(f"NeuroGenesis research report at http://{args.host}:{server.server_port}/report", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            lab.close()


if __name__ == "__main__":
    main()
