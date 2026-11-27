"""Interactive NeuroGenesis V1 & V2 research laboratory dashboard and report server."""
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
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import numpy as np

from .model import DEFAULT_GENOME, Hybrid, Room
from .v2.config import DEFAULT_GENOME_V2, FAST_MEMORY_RULES, sanitize_genome_v2
from .v2.envs import ProceduralRoom
from .v2.organism import NeuralOrganismV2

WEB = Path(__file__).with_name("web")
PROJECT = Path(__file__).resolve().parents[1]
LIMIT = 4096

FIELDS_V1 = {
    "sensory": ("Sensory neurons", 8, 64, 1),
    "recurrent": ("Recurrent neurons", 8, 192, 1),
    "value": ("Value neurons", 2, 32, 1),
    "motor": ("Motor neurons", 5, 40, 1),
    "density": ("Connection density", 0.01, 0.8, 0.01),
    "recurrent_density": ("Recurrent density", 0.01, 0.8, 0.01),
    "strength": ("Initial synaptic strength", 0.01, 3, 0.01),
    "plasticity": ("Plasticity rate", 0, 1, 0.001),
    "memory_capacity": ("Associative neurons", 8, 256, 1),
    "memory_decay": ("Memory decay", 0, 1, 0.0001),
    "threshold": ("Firing threshold", 0.1, 3, 0.01),
    "exc_fraction": ("Excitatory fraction", 0.1, 1, 0.01),
    "exploration": ("Exploration rate", 0, 1, 0.01),
}

FIELDS_V2 = {
    "n_sensory": ("Sensory neurons", 16, 128, 1),
    "n_wm": ("Working memory neurons", 16, 256, 1),
    "n_fast": ("Fast episodic units", 32, 512, 1),
    "n_slow": ("Slow semantic units", 32, 512, 1),
    "n_pred": ("Predictive units", 16, 256, 1),
    "n_value": ("Homeostatic/value units", 4, 64, 1),
    "n_motor": ("Motor WTA neurons", 8, 64, 1),
    "n_mod": ("Neuromodulatory units", 2, 32, 1),
    "fast_rule": ("Fast memory rule (0-5)", 0, 5, 1),
    "neuron_type": ("Neuron type (0=LIF,1=AdEx)", 0, 1, 1),
    "threshold": ("Firing threshold", 0.45, 2.0, 0.01),
    "binding_rate": ("Fast binding rate", 0.1, 1.0, 0.02),
    "memory_decay": ("Memory decay", 0.0, 0.05, 0.0001),
    "consolidation_rate": ("Consolidation rate", 0.001, 0.4, 0.005),
    "ach_explore": ("ACh exploration gain", 0.01, 0.6, 0.01),
    "wm_toggle_mod": ("WM toggle modulation", 0.0, 1.25, 0.05),
    "pred_horizon": ("Predictive horizon", 0.5, 2.6, 0.05),
}

# Preserve V1 module-level export name
FIELDS = FIELDS_V1

V2_TOGGLE_FLAGS = (
    "disable_spiking", "disconnect_motor", "disable_fast_memory", "disable_slow_memory",
    "disable_working_memory", "disable_recurrence", "disable_inhibition",
    "disable_reward_mod", "disable_plasticity", "disable_eligibility",
    "disable_replay", "disable_structural", "disable_predictive",
    "replace_snn_continuous_ann",
)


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
    def __init__(self, runs, seed=42, start_worker=True, mode="v1"):
        self.runs = Path(runs).resolve()
        self.cv = threading.Condition(threading.RLock())
        self.running = self.closed = False
        self.speed = 2
        self.process = None
        self.search_log = None
        self.seed = seed
        self.checkpoint = ""
        self.error = ""
        self.mode = "v2" if mode == "v2" else "v1"
        self.interventions: dict[str, bool] = {}
        self.room_overrides: dict = {}
        init_g = dict(DEFAULT_GENOME_V2) if self.mode == "v2" else dict(DEFAULT_GENOME)
        self.initialize(init_g, seed, mode=self.mode)
        if start_worker:
            threading.Thread(target=self.clock, daemon=True).start()

    def initialize(self, genome, seed, weights=None, checkpoint="", mode=None, interventions=None, room_overrides=None):
        self.mode = mode or self.mode
        if interventions is not None:
            self.interventions = dict(interventions)
        if room_overrides is not None:
            self.room_overrides = dict(room_overrides)
        if self.mode == "v2":
            g = sanitize_genome_v2(genome)
            room = ProceduralRoom(seed, dict(self.room_overrides))
            agent = NeuralOrganismV2(g, seed, n_actions=room.n_actions, interventions=self.interventions)
            if weights is not None:
                try:
                    agent.restore(weights)
                    agent.reset_episode()
                except Exception:
                    pass
            self.room, self.agent, self.genome, self.seed = room, agent, g, seed
        else:
            room = Room(seed, dict(self.room_overrides))
            agent = Hybrid(genome, seed, n_actions=5)
            if weights is not None:
                agent.restore(weights)
            self.room, self.agent, self.genome, self.seed = room, agent, dict(genome), seed
        self.running = False
        self.t = 0
        self.checkpoint = checkpoint
        self.error = ""
        self.history = deque([self.sample(None, None)], maxlen=256)
        self.events = deque(maxlen=24)
        self.raster = deque(maxlen=48)
        self.live_id = uuid4().hex
        self.journal = None

    def _obs_vec(self):
        return self.room.obs["state"] if self.mode == "v2" else self.room.obs

    def sample(self, a, r):
        obs_v = self._obs_vec()
        return {
            "t": self.t, "temperature": float(self.room.temp),
            "discomfort": (float(obs_v[0]) - 24.0) ** 2, "action": a, "reward": r,
        }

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
            db.execute("INSERT INTO meta VALUES(?,?,?,?,?)", (
                self.seed, json.dumps(plain(self.genome)), self.checkpoint,
                json.dumps(plain(self._obs_vec())), datetime.now(timezone.utc).isoformat(),
            ))
            db.execute("CREATE TABLE steps(t INTEGER PRIMARY KEY, data TEXT, obs TEXT, devices TEXT, event TEXT, circuit_stats TEXT)")

    def _stats_dict(self):
        return self.agent.resource_stats() if self.mode == "v2" else self.agent.circuit.stats

    def _net_detail(self):
        return self.agent.detail() if self.mode == "v2" else self.agent.circuit.detail()

    def advance(self):
        if self.t >= LIMIT:
            raise ValueError(f"Session reached its {LIMIT} interaction budget")
        self.ensure_journal()
        if self.mode == "v2":
            obs = self.room.obs
            action = int(self.agent.choose(obs))
            after, reward = self.room.step(action)
            self.agent.observe(obs, action, after, reward)
            after_vec = after["state"]
        else:
            obs = self.room.obs.copy()
            action = int(self.agent.choose(obs))
            after, reward = self.room.step(action)
            self.agent.observe(obs, action, after, reward)
            after_vec = after
        self.t += 1
        point = self.sample(action, float(reward))
        event = plain(self.agent.last_event)
        self.history.append(point)
        self.events.appendleft({"t": self.t, "action": action, "event": event})
        det = self._net_detail()
        self.raster.append(np.flatnonzero(det["spikes"]).astype(int).tolist())
        self.archive_state("latest")
        with closing(sqlite3.connect(self.journal / "session.sqlite")) as db, db:
            db.execute("INSERT INTO steps VALUES(?,?,?,?,?,?)", (
                self.t, json.dumps(point), json.dumps(plain(after_vec)), json.dumps(plain(self.room.devices)),
                json.dumps(event), json.dumps(plain(self._stats_dict())),
            ))
        if self.t >= LIMIT:
            self.running = False

    def clock(self):
        with self.cv:
            while not self.closed:
                if not self.running:
                    self.cv.wait()
                    continue
                self.cv.wait(1.0 / self.speed)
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
            det = self._net_detail()
            # Keep payload fast for large V2 networks by capping visual edge list to top 400 edges
            if len(det["pre"]) > 420:
                top_e = np.argsort(np.abs(det["weight"]))[-420:]
                det = {**det, "pre": det["pre"][top_e], "post": det["post"][top_e],
                       "weight": det["weight"][top_e], "arrivals": det["arrivals"][top_e]}
            v2_extra = {}
            if self.mode == "v2":
                v2_extra = {
                    "neuromod": dict(self.agent.neuromod),
                    "motor_counts": self.agent.last_motor_counts,
                    "motor_drive": self.agent.last_motor_drive,
                    "eligibility": self.agent.eligibility.trace_summary(),
                    "lag_salience": self.agent.eligibility.lag_salience,
                    "wm_bistable": self.agent.wm_bistable[: self.agent.n_actions],
                    "pred_dT": self.agent.last_pred_outcomes[:, 0],
                    "pred_fam": self.agent.last_pred_fam,
                    "value_activity": self.agent.value_activity[:5],
                    "fast_rule": FAST_MEMORY_RULES[int(self.genome["fast_rule"])],
                    "interventions": dict(self.interventions),
                    "toggle_flags": list(V2_TOGGLE_FLAGS),
                    "room_delay": int(self.room.delay),
                    "mapping": self.room.mapping,
                }
            return plain(dict(
                mode=self.mode, seed=self.seed, step=self.t, limit=LIMIT, speed=self.speed,
                running=self.running, session=self.live_id, checkpoint=self.checkpoint, error=self.error,
                current=self.history[-1], devices=self.room.devices, obs=self._obs_vec(),
                network=det, stats=self._stats_dict(), raster=list(self.raster),
                history=list(self.history), events=list(self.events), genome=self.genome,
                fields=FIELDS_V2 if self.mode == "v2" else FIELDS_V1, v2=v2_extra,
            ))

    def available_runs(self):
        return sorted((p.parent.name for p in self.runs.glob("*/study.sqlite")), reverse=True)

    def archive(self, run=None):
        options = self.available_runs()
        if run and run not in options:
            raise ValueError("Unknown study")
        run = run or (options[0] if options else None)
        data: dict = {
            "runs": options, "run": run, "version": "v1", "generations": [],
            "models": [], "checkpoints": [], "interventions": [], "latest_progress": "",
        }
        if self.process:
            data["search_status"] = self.process.poll()
            data["search_pid"] = self.process.pid
            data["search_log"] = str(self.search_log)
        if not run:
            return data
        folder = self.runs / run
        cfg_p = folder / "config.json"
        is_v2 = cfg_p.exists() and json.loads(cfg_p.read_text()).get("version") == "v2"
        data["version"] = "v2" if is_v2 else "v1"

        if is_v2:
            cks = sorted(str(p.relative_to(folder / "checkpoints")) for p in (folder / "checkpoints").glob("seed_*/gen_*.json"))
            data["checkpoints"] = cks[-120:]  # show most recent 120 checkpoints cleanly
            prog_p = folder / "progress" / "latest.md"
            if prog_p.exists():
                data["latest_progress"] = prog_p.read_text(encoding="utf-8")
        else:
            data["checkpoints"] = sorted(p.name for p in (folder / "checkpoints").glob("gen_*.json"))

        with closing(sqlite3.connect((folder / "study.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if is_v2 and "generations" in tables:
                data["generations"] = [dict(r) for r in db.execute(
                    """SELECT seed_run, gen, curriculum_level, best, median, mean, worst, variance, diversity,
                              pareto_size, species_count, val_fitness, val_l1_success, val_oneshot,
                              val_delayed, val_retention, mean_units, mean_ops, seconds
                       FROM generations ORDER BY seed_run, gen"""
                )]
                if "baselines" in tables:
                    for r in db.execute("SELECT model, regime, seeds, metrics FROM baselines ORDER BY regime, model"):
                        m = json.loads(r["metrics"])
                        data["models"].append({
                            "phase": r["regime"], "experiment": "L1_thermal",
                            "model": r["model"], "episodes": r["seeds"], "success": m.get("L1_success"),
                        })
                        if m.get("L4_delayed_interleaved") is not None:
                            data["models"].append({
                                "phase": r["regime"], "experiment": "L4_delayed_interleaved",
                                "model": r["model"], "episodes": r["seeds"], "success": m.get("L4_delayed_interleaved"),
                            })
                        if m.get("L5_continuous") is not None:
                            data["models"].append({
                                "phase": r["regime"], "experiment": "L5_continuous",
                                "model": r["model"], "episodes": r["seeds"], "success": m.get("L5_continuous"),
                            })
                if "interventions" in tables:
                    data["interventions"] = [json.loads(r["metrics"]) for r in db.execute("SELECT metrics FROM interventions")]
            else:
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
            group = groups.setdefault(key, {"n": 0, "sum": 0.0, "valid": 0})
            group["n"] += 1
            val = metric.get("success") if "success" in metric else metric.get("accuracy")
            if val is not None:
                group["sum"] += float(val)
                group["valid"] += 1
        return [
            {"phase": p, "experiment": x, "model": m, "episodes": v["n"],
             "success": v["sum"] / v["valid"] if v["valid"] else None}
            for (p, x, m), v in sorted(groups.items())
        ]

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
                self.speed = number(body["speed"], 0.25, 20.0)
            elif name == "switch_mode":
                m = "v2" if body.get("mode") == "v2" else "v1"
                g = dict(DEFAULT_GENOME_V2) if m == "v2" else dict(DEFAULT_GENOME)
                self.initialize(g, self.seed, mode=m, interventions={}, room_overrides={})
            elif name == "reset":
                seed = number(body.get("seed", self.seed), 0, 2**31 - 1, True)
                fields = FIELDS_V2 if self.mode == "v2" else FIELDS_V1
                edited = {}
                for k, v in body.get("genome", {}).items():
                    if k not in fields or k not in self.genome:
                        raise ValueError(f"Unknown genome field: {k}")
                    _, lo, hi, step = fields[k]
                    edited[k] = number(v, lo, hi, step == 1)
                self.initialize({**self.genome, **edited}, seed)
            elif name == "toggle_intervention":
                if self.mode != "v2":
                    raise ValueError("Switch to V2 mode to toggle V2 population interventions")
                flag = str(body["flag"])
                if flag not in V2_TOGGLE_FLAGS:
                    raise ValueError(f"Unknown intervention flag: {flag}")
                cur = bool(self.interventions.get(flag, False))
                new_flags = dict(self.interventions)
                new_flags[flag] = not cur
                # Preserve learned memory weights on cloned organism when toggling live!
                saved = self.agent.state()
                self.initialize(self.genome, self.seed, weights=saved, checkpoint=self.checkpoint, mode="v2", interventions=new_flags)
            elif name == "reset_wm":
                if self.mode != "v2":
                    raise ValueError("Working memory reset is a V2 feature")
                self.agent.reset_working_memory()
            elif name == "erase_fast_memory":
                if self.mode == "v2":
                    self.agent.memory.erase_fast()
                else:
                    self.agent.memory.fast_weights.fill(0.0)
            elif name == "edit_synapse":
                if self.mode != "v2":
                    raise ValueError("Synapse editing is enabled in V2 mode")
                pop_name = str(body.get("pop", "wm"))
                pop = {"sensory": self.agent.sensory, "wm": self.agent.wm, "motor": self.agent.motor}.get(pop_name)
                if pop is None:
                    raise ValueError("Unknown population")
                pre = number(body["pre"], 0, pop.n - 1, True)
                post = number(body["post"], 0, pop.n - 1, True)
                w = number(body["weight"], -3.0, 3.0, False)
                pop.edit_weight(pre, post, w)
            elif name == "set_room":
                if "temp" in body:
                    self.room.temp = number(body["temp"], 5.0, 60.0, False)
                    self.room.obs = self.room._sense()
                if "delay" in body and self.mode == "v2":
                    d = number(body["delay"], 0, 6, True)
                    self.room.delay = d
                    self.room.queue = [0] * d
                if "mapping" in body:
                    mp = [int(x) for x in body["mapping"]]
                    if sorted(mp) != list(range(len(mp))):
                        raise ValueError("mapping must be a permutation")
                    self.room.mapping = np.asarray(mp, dtype=int)
            elif name == "demonstrate":
                act = number(body["action"], 1, self.agent.n_actions - 1 if self.mode == "v2" else 4, True)
                dt = number(body.get("delta_temp", -1.8), -5.0, 5.0, False)
                if self.mode == "v2":
                    self.agent.observe_instruction(self.room.obs, act, np.array([dt, 0.0, 0.0, 0.0, 0.0, 30.0]))
                else:
                    self.agent.instruction(self.room.obs.copy(), act, np.array([dt, 0.0, 0.0, 0.0, 0.0]))
            elif name == "load":
                study = self.archive(body["run"])
                checkpoint = body["checkpoint"]
                if checkpoint not in study["checkpoints"]:
                    raise ValueError("Unknown checkpoint")
                folder = self.runs / study["run"]
                ck_path = (folder / "checkpoints" / checkpoint).resolve()
                if not ck_path.is_relative_to(folder):
                    raise ValueError("Checkpoint path outside run")
                ck = json.loads(ck_path.read_text())
                state_rel = ck.get("best_state") or (ck.get("champion") or {}).get("state_path", "")
                weights = None
                if state_rel:
                    path = (folder / state_rel).resolve()
                    if path.is_relative_to(folder) and path.is_file():
                        with np.load(path, allow_pickle=False) as pack:
                            weights = dict(pack)
                target_mode = "v2" if study["version"] == "v2" else "v1"
                self.initialize(ck["best_genome"], self.seed, weights, study["run"] + "/" + checkpoint, mode=target_mode)
            elif name == "search":
                if self.process and self.process.poll() is None:
                    raise ValueError("An evolutionary search is running")
                pop = number(body["population"], 2, 128, True)
                rate = number(body["mutation"], 0.0, 1.0)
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
    server_version = "NeuroGenesis/2"

    def send(self, code, content, mime="application/json", head_only=False):
        if mime == "application/json":
            content = json.dumps(plain(content), allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if not head_only:
            self.wfile.write(content)

    def _handle_read(self, head_only=False):
        path = urlparse(self.path)
        try:
            if path.path == "/api/state":
                self.send(200, self.server.lab.frame(), head_only=head_only)
            elif path.path == "/api/archive":
                self.send(200, self.server.lab.archive(parse_qs(path.query).get("run", [None])[0]), head_only=head_only)
            elif path.path in ("/report", "/report/"):
                report_html = self.server.reports / "final_report.html"
                if not report_html.exists():
                    self.send(404, {"error": "V1 report not found"}, head_only=head_only)
                    return
                raw = report_html.read_text(encoding="utf-8")
                bar = (
                    '<div style="position:sticky;top:0;z-index:10;background:#fbfcf9;border-bottom:1px solid #d6ded5;'
                    'padding:10px 20px;display:flex;gap:14px;flex-wrap:wrap;align-items:center;font:14px/1.2 system-ui,sans-serif">'
                    '<a href="/" style="font-weight:700;color:#0c4446;text-decoration:none">&larr; Live Lab</a>'
                    '<a href="/report/v2" style="font-weight:700;color:#1d6b52;text-decoration:none">V2 Report</a>'
                    '<a href="/report/v2/progress" style="color:#b35c1e;text-decoration:none">Live Overnight Progress</a>'
                    '<span style="color:#8a9b95">| V1:</span>'
                    '<a href="/report/final_report.pdf">PDF</a>'
                    '<a href="/report/final_report.md">MD</a>'
                    '<a href="/report/experiment_summary.csv">CSV</a>'
                    '</div>'
                )
                self.send(200, raw.replace("<body>", "<body>" + bar, 1).encode("utf-8"), "text/html; charset=utf-8", head_only=head_only)
            elif path.path in ("/report/v2", "/report/v2/"):
                v2_html = self.server.reports / "v2" / "final_report.html"
                if not v2_html.exists():
                    # Fall back gracefully to live progress report if full overnight report isn't finished yet!
                    return self._serve_v2_progress(head_only)
                raw = v2_html.read_text(encoding="utf-8")
                bar = (
                    '<div style="position:sticky;top:0;z-index:10;background:#fbfcf9;border-bottom:1px solid #d6ded5;'
                    'padding:10px 20px;display:flex;gap:12px;flex-wrap:wrap;align-items:center;font:13px/1.2 system-ui,sans-serif">'
                    '<a href="/" style="font-weight:700;color:#0c4446;text-decoration:none">&larr; Live Lab</a>'
                    '<a href="/report" style="color:#53675c;text-decoration:none">V1 Baseline Report</a>'
                    '<a href="/report/v2/progress" style="color:#b35c1e;font-weight:600;text-decoration:none">Live Progress</a>'
                    '<span style="color:#8a9b95">| V2:</span>'
                    '<a href="/report/v2/final_report.pdf">PDF</a>'
                    '<a href="/report/v2/final_report.md">MD</a>'
                    '<a href="/report/v2/executive_summary.md">Exec Summary</a>'
                    '<a href="/report/v2/comparison_v1_v2.csv">V1 vs V2 CSV</a>'
                    '<a href="/report/v2/baseline_comparison.csv">Baselines CSV</a>'
                    '<a href="/report/v2/ablation_results.csv">Interventions CSV</a>'
                    '<a href="/report/v2/generation_summary.parquet">Gens Parquet</a>'
                    '<a href="/report/v2/best_architectures.json">Best Archs JSON</a>'
                    '</div>'
                )
                self.send(200, raw.replace("<body>", "<body>" + bar, 1).encode("utf-8"), "text/html; charset=utf-8", head_only=head_only)
            elif path.path in ("/report/v2/progress", "/report/v2/progress/"):
                self._serve_v2_progress(head_only)
            elif path.path.startswith("/report/"):
                rel = path.path[len("/report/"):]
                target = (self.server.reports / rel).resolve()
                if not target.is_relative_to(self.server.reports) or not target.is_file():
                    self.send(404, {"error": "Unknown report artifact"}, head_only=head_only)
                    return
                mime = {
                    ".html": "text/html; charset=utf-8", ".pdf": "application/pdf",
                    ".md": "text/markdown; charset=utf-8", ".csv": "text/csv; charset=utf-8",
                    ".json": "application/json; charset=utf-8", ".png": "image/png",
                    ".parquet": "application/octet-stream",
                }.get(target.suffix.lower(), "application/octet-stream")
                self.send(200, target.read_bytes(), mime, head_only=head_only)
            elif path.path in {"/", "/app.js", "/lab.css", "/mark.svg"}:
                name, mime = {
                    "/": ("index.html", "text/html; charset=utf-8"),
                    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                    "/lab.css": ("lab.css", "text/css; charset=utf-8"),
                    "/mark.svg": ("mark.svg", "image/svg+xml"),
                }[path.path]
                self.send(200, (WEB / name).read_bytes(), mime, head_only=head_only)
            else:
                self.send(404, {"error": "Unknown resource"}, head_only=head_only)
        except ValueError as exc:
            self.send(400, {"error": str(exc)}, head_only=head_only)
        except Exception as exc:
            self.send(500, {"error": str(exc)}, head_only=head_only)

    def _serve_v2_progress(self, head_only=False):
        import markdown as md_lib
        prog_md = self.server.reports / "v2" / "latest_progress.md"
        txt = prog_md.read_text(encoding="utf-8") if prog_md.exists() else "# NeuroGenesis V2 Overnight Run\n\nWaiting for first periodic progress snapshot (updates every 30 minutes). Inspect the **Run archive** tab in the dashboard for live per-generation metrics!"
        html = (
            '<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="30">'
            '<title>NeuroGenesis V2 Live Progress</title>'
            '<style>body{font:15px/1.6 system-ui,sans-serif;max-width:980px;margin:0 auto;padding:24px;background:#fbfcf9;color:#1b2b25}'
            'table{border-collapse:collapse;width:100%}th,td{border:1px solid #d4ddd6;padding:6px 8px}th{background:#eef4ef}</style></head><body>'
            '<div style="margin-bottom:16px"><a href="/">&larr; Live Lab</a> · <a href="/report/v2">V2 Final Report</a> · <a href="/report">V1 Report</a> (auto-refreshes every 30s)</div>'
            + md_lib.markdown(txt, extensions=["tables"]) + "</body></html>"
        )
        self.send(200, html.encode("utf-8"), "text/html; charset=utf-8", head_only=head_only)

    def do_GET(self):
        self._handle_read(head_only=False)

    def do_HEAD(self):
        self._handle_read(head_only=True)

    def do_POST(self):
        try:
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                raise ValueError("Request origin differs from this local dashboard")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Send a JSON control request")
            size = number(self.headers.get("Content-Length", 0), 0, 16384, True)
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
    parser.add_argument("--mode", choices=("v1", "v2"), default="v2")
    parser.add_argument("--runs", type=Path, default=PROJECT / "runs")
    parser.add_argument("--reports", type=Path, default=PROJECT / "reports")
    args = parser.parse_args()
    lab = Lab(args.runs, args.seed, mode=args.mode)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.lab = lab
        server.reports = args.reports.resolve()
        print(f"NeuroGenesis V2 Lab at http://{args.host}:{server.server_port}/", flush=True)
        print(f"NeuroGenesis V2 Report at http://{args.host}:{server.server_port}/report/v2", flush=True)
        print(f"NeuroGenesis V2 Live Progress at http://{args.host}:{server.server_port}/report/v2/progress", flush=True)
        print(f"NeuroGenesis V1 Baseline Report at http://{args.host}:{server.server_port}/report", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            lab.close()


if __name__ == "__main__":
    main()
