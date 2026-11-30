"""Temper v3 explorer: a read-only web app over the v3 runs.

  python3 explorer/server.py --port 4111

Serves the precomputed caches from explorer/.cache (build them with
explorer/build.py), queries run databases read-only for lineage detail and
runs live room simulations with the project's own simulator.
"""

import argparse
import array
import gzip
import json
import math
import mimetypes
import random
import sqlite3
import sys
import threading
import time
import traceback
import zlib
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from temper.v3.endurance import endurance_order  # noqa: E402
from temper.v3.evolution import breed  # noqa: E402
from temper.v3.room import MODES, Case, seed_for  # noqa: E402
from temper.v3.trials import BASELINES, INTERVENTIONS, ranked  # noqa: E402
from sim import CACHE, RUNS, TIMED, arm_setup, connect, read, simulate, simulate_regression  # noqa: E402

STATIC = HERE / "static"
FORK = 9480
SNAPSHOT_EVERY = 50
MAX_STAGE4_TICKS = 20000
_blob_lock = threading.Lock()
_blobs = {}


# ----------------------------------------------------------------------------- caches


def cached_json(name):
    """Return (raw, gzipped) bytes for a cache file, reloading if it changed on disk."""
    path = CACHE / name
    stamp = path.stat().st_mtime
    with _blob_lock:
        hit = _blobs.get(name)
        if hit and hit[0] == stamp:
            return hit[1], hit[2]
    raw = path.read_bytes()
    packed = gzip.compress(raw, 6)
    with _blob_lock:
        _blobs[name] = (stamp, raw, packed)
    return raw, packed


@lru_cache(maxsize=None)
def checkpoint(arm):
    path = TIMED if arm == "plastic-timed" else RUNS[arm]
    db = connect(path / "run.sqlite3")
    try:
        return json.loads(db.execute("SELECT data FROM checkpoint WHERE id=1").fetchone()[0])
    finally:
        db.close()


@lru_cache(maxsize=None)
def life():
    meta = json.loads((CACHE / "life.json").read_text())
    n = meta["ticks"]
    temps, health = array.array("f"), array.array("f")
    buttons, devices = array.array("b"), array.array("B")
    with open(CACHE / "life.bin", "rb") as f:
        temps.fromfile(f, n)
        health.fromfile(f, n)
        buttons.fromfile(f, n)
        devices.fromfile(f, n)
    return meta, temps, health, buttons, devices


def life_window(start, stop, bins):
    meta, temps, health, buttons, devices = life()
    n = meta["ticks"]
    start = max(0, min(n - 1, start))
    stop = max(start + 1, min(n, stop))
    lo, hi = 23, 25
    span = stop - start
    if span <= bins:
        return {"raw": True, "start": start, "stop": stop, "tick": list(range(start + 1, stop + 1)),
                "temperature": [round(x, 3) for x in temps[start:stop]],
                "health": [round(x, 4) for x in health[start:stop]],
                "button": list(buttons[start:stop]), "devices": list(devices[start:stop])}
    width = span / bins
    out = {k: [] for k in ("t0", "t1", "tmin", "tmean", "tmax", "hmin", "comfort", "presses", "ac", "heater",
                           "light", "power", "vent", "heating", "cooling")}
    for b in range(bins):
        a = start + int(b * width)
        z = start + int((b + 1) * width)
        if z <= a:
            continue
        seg = temps[a:z]
        m = len(seg)
        out["t0"].append(a + 1)
        out["t1"].append(z)
        out["tmin"].append(round(min(seg), 3))
        out["tmax"].append(round(max(seg), 3))
        out["tmean"].append(round(sum(seg) / m, 3))
        out["hmin"].append(round(min(health[a:z]), 4))
        out["comfort"].append(round(sum(lo <= x <= hi for x in seg) / m, 4))
        out["presses"].append(sum(1 for x in buttons[a:z] if x >= 0))
        dv = devices[a:z]
        for key, bit in (("ac", 1), ("heater", 2), ("light", 4), ("power", 8), ("vent", 16)):
            out[key].append(round(sum(1 for x in dv if x & bit) / m, 3))
        # What actually acts on the room: heating needs power; cooling needs power, vent and AC.
        out["heating"].append(round(sum(1 for x in dv if (x & 10) == 10) / m, 3))
        out["cooling"].append(round(sum(1 for x in dv if (x & 25) == 25) / m, 3))
    out.update(raw=False, start=start, stop=stop, width=width)
    return out


# ----------------------------------------------------------------------------- lineages


def bigints(value):
    """JSON numbers above 2**53 lose precision in browsers; send room seeds as strings."""
    if isinstance(value, dict):
        return {k: bigints(v) for k, v in value.items()}
    if isinstance(value, list):
        return [bigints(v) for v in value]
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > 2 ** 53:
        return str(value)
    return value


def lineage_db(arm, gen):
    if arm == "plastic" and gen >= FORK:
        raise KeyError("plastic main run ends at generation 9479; later generations live in branches")
    return RUNS[arm] / "run.sqlite3"


def gen_of(ident):
    if len(ident) != 11 or ident[0] != "g" or ident[7] != "-":
        raise ValueError("controller IDs look like g008775-000")
    return int(ident[1:7]), int(ident[8:])


def generation_rows(arm, gen):
    db = connect(lineage_db(arm, gen))
    try:
        summary = db.execute("SELECT summary FROM generations WHERE generation=?", (gen,)).fetchone()
        rows = db.execute("SELECT id, data FROM lineages WHERE id >= ? AND id < ? ORDER BY id",
                          (f"g{gen:06d}-", f"g{gen + 1:06d}-")).fetchall()
    finally:
        db.close()
    return (json.loads(summary[0]) if summary else None), [dict(json.loads(d), id=i) for i, d in rows]


def individual(arm, ident):
    gen, _ = gen_of(ident)
    db = connect(lineage_db(arm, gen))
    try:
        row = db.execute("SELECT data FROM lineages WHERE id=?", (ident,)).fetchone()
        if row is None:
            raise KeyError(f"{ident} has no lineage record in {arm}")
        record = dict(json.loads(row[0]), id=ident)
        chain = []
        parent = record["parent"]
        while parent and len(chain) < 400:
            r = db.execute("SELECT data FROM lineages WHERE id=?", (parent,)).fetchone()
            if r is None:
                break
            d = json.loads(r[0])
            s = d["score"]
            chain.append({"id": parent, "survival": s["survival"], "comfort": s["comfort"],
                          "excursion": s["excursion"], "ticks_alive": s.get("ticks_alive"),
                          "donor": (d.get("donor") or {}).get("id")})
            parent = d["parent"]
        nxt = db.execute("SELECT id, data FROM lineages WHERE id >= ? AND id < ? ORDER BY id",
                         (f"g{gen + 1:06d}-", f"g{gen + 2:06d}-")).fetchall()
        children = [i for i, d in nxt if json.loads(d)["parent"] == ident]
        pupils = [i for i, d in nxt if (json.loads(d).get("donor") or {}).get("id") == ident]
        summary = db.execute("SELECT summary FROM generations WHERE generation=?", (gen,)).fetchone()
    finally:
        db.close()
    return {"record": record, "ancestors": chain, "children": children, "pupils": pupils,
            "elite_of_generation": bool(summary) and json.loads(summary[0])["elite"] == ident}


# ----------------------------------------------------------------------------- controller recovery


def elite_db(arm):
    return sqlite3.connect(f"file:{CACHE / f'elites-{arm}.sqlite3'}?mode=ro", uri=True)


def special_profiles():
    out = {}
    for arm in ("fixed", "plastic"):
        for p in checkpoint(arm)["archive"]:
            out[(arm, p["id"])] = {k: p[k] for k in ("id", "parent", "genes", "donor")}
    champ = checkpoint("fixed").get("endurance_champion")
    if champ:
        out[("fixed", champ["id"])] = champ
    return out


def recover(arm, ident):
    """Genes for any evaluated controller: snapshots + deterministic re-breeding."""
    gen, idx = gen_of(ident)
    special = special_profiles().get((arm, ident))
    if special:
        return special, "saved profile"
    if arm in ("alpha", "beta") and gen >= FORK:
        db = connect(RUNS[arm] / "run.sqlite3")
        try:
            row = db.execute("SELECT json_zlib FROM evaluation_history WHERE generation=?", (gen,)).fetchone()
        finally:
            db.close()
        if row is None:
            cp = checkpoint(arm)
            if cp["generation"] == gen:
                return next(p for p in cp["population"] if p["id"] == ident), "branch checkpoint"
            raise KeyError(f"no saved population for {arm} generation {gen}")
        pop = json.loads(zlib.decompress(row[0]))["population"]
        return next(p for p in pop if p["id"] == ident), "branch evaluation history"
    base = "plastic" if arm in ("alpha", "beta") else arm
    cp = checkpoint(base)
    if gen == cp["generation"]:
        return next(p for p in cp["population"] if p["id"] == ident), "checkpoint population"
    edb = elite_db(base)
    try:
        hit = edb.execute("SELECT profile FROM elites WHERE gen=? AND id=?", (gen, ident)).fetchone()
        if hit:
            p = json.loads(zlib.decompress(hit[0]))
            return {k: p[k] for k in ("id", "parent", "genes", "donor")}, "elite cache"
        start = (gen // SNAPSHOT_EVERY) * SNAPSHOT_EVERY
        snap = edb.execute("SELECT population FROM snapshots WHERE gen=?", (start,)).fetchone()
    except sqlite3.OperationalError:
        snap = None
    finally:
        edb.close()
    if snap is None:
        raise KeyError("population snapshots are not built yet; only elites, finalists and the champion are available")
    population = json.loads(zlib.decompress(snap[0]))
    config, genome, _ = arm_setup(base)
    db = connect(RUNS[base] / "run.sqlite3")
    try:
        for g in range(start, gen + 1):
            if g == gen:
                return population[idx], f"rebuilt from generation {start} snapshot"
            rows = db.execute("SELECT id, data FROM lineages WHERE id >= ? AND id < ? ORDER BY id",
                              (f"g{g:06d}-", f"g{g + 1:06d}-")).fetchall()
            for p, (name, raw) in zip(population, rows, strict=True):
                if p["id"] != name:
                    raise ValueError(f"lineage mismatch at {name}")
                p["score"] = json.loads(raw)["score"]
            if "ticks_alive" in population[0]["score"]:
                order = endurance_order(population)
                elite = order[0]
            else:
                order = ranked(population)
                elite = max(order, key=lambda p: (p["score"]["survival"], p["score"]["comfort"]))
            population = breed(genome, config, g, order, elite)
    finally:
        db.close()
    raise KeyError(ident)


def edge_effects(genome_raw, genes):
    from temper.v3.brain import INPUTS, OUTPUTS
    kinds = {**{n: "sensory_relay" for n in INPUTS}, **{n: "output_projection" for n in OUTPUTS}, **genes["nodes"]}
    table = {(c["source"], c["target"]): c for c in genome_raw["connections"]}
    out = []
    for s, t in genes["edges"]:
        c = table.get((kinds.get(s), kinds.get(t)), {})
        out.append([s, t, c.get("effect", "?"), bool(c.get("memory"))])
    return kinds, out


def brain_payload(arm, ident):
    profile, source = recover(arm, ident)
    base = "plastic" if arm in ("alpha", "beta", "plastic-timed") else arm
    _, _, raw = arm_setup(base if base in RUNS else "plastic")
    kinds, edges = edge_effects(raw, profile["genes"])
    return {"profile": profile, "source": source, "kinds": kinds, "edges": edges, "arm": arm}


# ----------------------------------------------------------------------------- simulation


def run_simulation(params):
    arm = params.get("arm", "fixed")
    if arm not in RUNS:
        raise ValueError("unknown arm")
    ident = params.get("id") or ""
    condition = params.get("condition", "intact")
    stage = int(params.get("stage", 3))
    mode = params.get("mode", "remap")
    if stage not in (1, 2, 3, 4) or mode not in MODES:
        raise ValueError("stage must be 1–4 and mode fixed, shuffled or remap")
    seed_text = str(params.get("seed", "1")).strip()
    seed = int(seed_text) if seed_text.isdigit() else seed_for("explorer-lab", seed_text)
    cap = None
    if stage == 4:
        cap = max(10, min(MAX_STAGE4_TICKS, int(params.get("max_ticks", 2000))))
    config, genome, _ = arm_setup(arm if arm in ("fixed", "plastic") else "plastic")
    profile = None
    if ident == "baseline/regression":
        t = time.time()
        result = simulate_regression(Case(stage, mode, seed), max_ticks=cap)
        result.update(seed=str(seed), id=ident, arm=arm, fixed_wiring=False, seconds=round(time.time() - t, 3))
        return result
    if ident.startswith("baseline/"):
        condition = ident.split("/", 1)[1]
        if condition not in BASELINES:
            raise ValueError("unknown baseline")
    else:
        if condition not in INTERVENTIONS:
            raise ValueError("unknown condition")
        profile, _ = recover(arm, ident)
    t = time.time()
    result = simulate(genome, config, Case(stage, mode, seed), profile, condition, max_ticks=cap)
    result["seed"] = str(seed)
    result["id"] = ident
    result["arm"] = arm
    result["fixed_wiring"] = bool(config["brain"].get("fixed_wiring"))
    result["seconds"] = round(time.time() - t, 3)
    return result


# ----------------------------------------------------------------------------- http

CACHE_FILES = {"/api/summary": "summary.json", "/api/generations": "generations.json",
               "/api/topology": "topology.json", "/api/heldout": "heldout.json",
               "/api/endurance": "endurance.json", "/api/life-meta": "life.json",
               "/api/regression": "regression.json"}
RUN_FILES = {"fixed-report": RUNS["fixed"] / "report.html", "plastic-report": TIMED / "report.md",
             "plastic-results": TIMED / "results.json", "fixed-champion": RUNS["fixed"] / "endurance-champion.json"}


class Handler(BaseHTTPRequestHandler):
    server_version = "TemperExplorer/1"

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def send(self, status, body, ctype, gz=None, cache="no-cache"):
        accepts = "gzip" in (self.headers.get("Accept-Encoding") or "")
        if gz is None and accepts and len(body) > 2048 and ctype.split(";")[0] in (
                "application/json", "text/html", "text/css", "text/javascript", "application/javascript",
                "text/markdown", "text/plain"):
            gz = gzip.compress(body, 5)
        payload = gz if (gz is not None and accepts) else body
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", cache)
        if payload is gz:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def json(self, data, status=200):
        self.send(status, json.dumps(data, separators=(",", ":"), allow_nan=False).encode(),
                  "application/json; charset=utf-8")

    def fail(self, status, message):
        self.json({"error": message}, status)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in CACHE_FILES:
                name = CACHE_FILES[url.path]
                if not (CACHE / name).exists():
                    return self.fail(503, f"{name} is still being built; run explorer/build.py")
                raw, packed = cached_json(name)
                return self.send(200, raw, "application/json; charset=utf-8", gz=packed)
            if url.path == "/api/status":
                built = {name: (CACHE / name).exists() for name in CACHE_FILES.values()}
                return self.json({"built": built, "time": time.time()})
            if url.path == "/api/life":
                return self.json(life_window(int(q.get("from", 0)), int(q.get("to", 10 ** 9)),
                                             max(50, min(2000, int(q.get("bins", 600))))))
            if url.path == "/api/generation":
                arm, gen = q.get("arm", "fixed"), int(q.get("gen", 0))
                summary, rows = generation_rows(arm, gen)
                return self.json(bigints({"arm": arm, "gen": gen, "summary": summary, "rows": rows}))
            if url.path == "/api/individual":
                return self.json(bigints(individual(q.get("arm", "fixed"), q["id"])))
            if url.path == "/api/brain":
                return self.json(brain_payload(q.get("arm", "fixed"), q["id"]))
            if url.path.startswith("/runfile/"):
                key = url.path.removeprefix("/runfile/")
                path = RUN_FILES.get(key)
                if path is None or not path.exists():
                    return self.fail(404, "unknown run file")
                ctype = {".html": "text/html; charset=utf-8", ".md": "text/plain; charset=utf-8",
                         ".json": "application/json; charset=utf-8"}[path.suffix]
                return self.send(200, path.read_bytes(), ctype)
            return self.static(url.path)
        except (KeyError, ValueError) as exc:
            return self.fail(400, str(exc).strip("'\""))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self.fail(500, f"{type(exc).__name__}: {exc}")

    def do_POST(self):
        url = urlparse(self.path)
        try:
            length = min(int(self.headers.get("Content-Length") or 0), 100_000)
            params = json.loads(self.rfile.read(length) or b"{}")
            if url.path == "/api/simulate":
                return self.json(run_simulation(params))
            return self.fail(404, "unknown endpoint")
        except (KeyError, ValueError) as exc:
            return self.fail(400, str(exc).strip("'\""))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self.fail(500, f"{type(exc).__name__}: {exc}")

    def static(self, path):
        if path in ("", "/"):
            path = "/index.html"
        target = (STATIC / path.lstrip("/")).resolve()
        if STATIC.resolve() not in target.parents or not target.is_file():
            return self.fail(404, "not found")
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype in ("text/javascript", "application/javascript"):
            ctype = "text/javascript; charset=utf-8"
        elif ctype.startswith("text/"):
            ctype += "; charset=utf-8"
        cache = "max-age=86400" if "/vendor/" in path else "no-cache"
        self.send(200, target.read_bytes(), ctype, cache=cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=4111)
    a = parser.parse_args()
    ThreadingHTTPServer.daemon_threads = True
    with ThreadingHTTPServer((a.host, a.port), Handler) as server:
        print(f"Temper v3 explorer at http://{a.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
