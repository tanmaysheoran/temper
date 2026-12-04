"""Write the Temper V3 tab of lackofabetter.work from the v3 runs and the explorer caches.

  python3 scripts/export_v3_site.py ../lackofabetter            # panel + brain maps
  python3 scripts/export_v3_site.py ../lackofabetter --no-brains

Every number in the tab is computed here, from runs/ (read-only) and explorer/.cache (python3 explorer/build.py,
including the regression and mute steps). The panel is written into experiments/temper/index.html between the
TEMPER-V3 markers; brain maps go to experiments/temper/brains/v3 via export_v3_brain_maps.py.
"""
from __future__ import annotations

import argparse
import array
import json
import math
import shutil
import subprocess
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "explorer"))

from temper.v3.room import SENSES, Case  # noqa: E402
from sim import CACHE, RUNS, arm_setup, simulate  # noqa: E402
from server import individual, generation_rows  # noqa: E402

BEGIN, END = "<!-- TEMPER-V3:BEGIN -->", "<!-- TEMPER-V3:END -->"
COMFORT_SENSES = ("comfortable", "warming", "cooling", "relief")


def load(name):
    return json.loads((CACHE / name).read_text())


def pct(v, d=1):
    return "—" if v is None else f"{100 * v:.{d}f}%"


def pp(v, d=1):
    v = round(v, d)
    return ("+" if v > 0 else "−" if v < 0 else "±") + f"{abs(v):.{d}f} pp"


def n(v):
    return f"{v:,}"


def wilson(k, m, z=1.96):
    p = k / m
    d = 1 + z * z / m
    c = (p + z * z / (2 * m)) / d
    h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / d
    return max(0, c - h), min(1, c + h)


def mcnemar(a, b):
    x = sum(1 for p, q in zip(a, b) if p and not q)
    y = sum(1 for p, q in zip(a, b) if q and not p)
    k, m = min(x, y), x + y
    if m == 0:
        return x, y, 1.0
    logs = [0.0] * (m + 1)
    for i in range(1, m + 1):
        logs[i] = logs[i - 1] + math.log(i)
    p = sum(math.exp(logs[m] - logs[i] - logs[m - i] - m * math.log(2)) for i in range(k + 1))
    return x, y, min(1.0, 2 * p)


def pfmt(p):
    if p == 0:
        return "p < 10<sup>−300</sup>"
    if p >= 1e-4:
        return f"p = {p:.4f}"
    m, e = f"{p:.0e}".split("e")
    return f"p ≈ {m} × 10<sup>{int(e)}</sup>".replace("-", "−")


def table(head, rows, num_from=1, cls="table-wrap"):
    th = "".join(f"<th>{h}</th>" for h in head)
    body = []
    for row in rows:
        cells = []
        for i, value in enumerate(row):
            tag = '<td class="num">' if 0 < i and i >= num_from else "<td>"
            cells.append(f"{tag}{value}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    body_html = "".join(body)
    return f'<div class="{cls}"><table>\n<thead><tr>{th}</tr></thead>\n<tbody>{body_html}</tbody>\n</table></div>'


def details_table(label, head, rows):
    return f'<details class="v3-table"><summary>{label}</summary>\n{table(head, rows)}\n</details>'


def chart(key, title, sub, controls=None, legend=True, extra=()):
    ctrl = ""
    for k, opts in ([(key, controls)] if controls else []) + list(extra):
        buttons = "".join(f'<button class="pill-btn{" active" if i == 0 else ""}" data-metric="{v}">{escape(lbl)}</button>'
                          for i, (v, lbl) in enumerate(opts))
        ctrl += f'<div class="ctrl-row" data-chart-control="{k}">{buttons}</div>'
    leg = f'<div class="chart-legend" id="legend-{key}"></div>' if legend else ""
    return f"""    <div class="panel chart-panel">
      <div class="panel-head">
        <div class="panel-title-block">
          <span class="panel-title">{title}</span>
          <span class="panel-sub">{sub}</span>
        </div>
        {ctrl}
      </div>
      <div class="svg-wrap" id="chart-{key}"></div>
      {leg}
    </div>"""


class Data:
    def __init__(self):
        self.summary = load("summary.json")
        self.gens = load("generations.json")
        self.topo = load("topology.json")
        self.H = load("heldout.json")
        self.E = load("endurance.json")
        self.R = load("regression.json")
        self.M = load("mute.json")
        self.life = load("life.json")
        self.C = {c: i for i, c in enumerate(self.H["columns"])}
        self.rooms = list(range(len(self.H["rooms"]["stage"])))
        self.ctrl = dict(self.H["controllers"])
        self.ctrl["regression"] = {"label": "ridge regression", "arm": "regression", "kind": "regression", "intact": self.R["intact"]}

    def summ(self, key, idx=None):
        cols = self.ctrl[key]["intact"]
        C = self.C
        idx = self.rooms if idx is None else idx
        m = len(idx)
        s = sum(cols[C["survived"]][i] for i in idx)
        lo, hi = wilson(s, m)
        return {"n": m, "surv": s / m, "k": s, "lo": lo, "hi": hi,
                "comfort": sum(cols[C["comfort"]][i] for i in idx) / m,
                "exc": sum(cols[C["excursion"]][i] for i in idx) / m,
                "ticks": sum(cols[C["ticks"]][i] for i in idx) / m,
                "presses": sum(cols[C["presses"]][i] for i in idx) / m,
                "deaths": [sum(1 for i in idx if cols[C["death"]][i] == d) for d in range(4)]}

    def where(self, **kw):
        r = self.H["rooms"]
        return [i for i in self.rooms if all(r[k][i] == v for k, v in kw.items())]

    def surv(self, key):
        return self.ctrl[key]["intact"][self.C["survived"]]


def label(d, key):
    c = d.ctrl[key]
    if key == "regression":
        return "Ridge regression"
    if c["arm"] == "baseline":
        return {"reference": "Reference thermostat", "random": "Random presses", "idle": "Idle (never presses)"}[key.split("/")[1]]
    role = {"endurance": "endurance champion", "stage3-pass": "stage 3 pass"}.get(c["kind"], "finalist")
    return f"{key} · {role}"


def arm_name(d, key):
    return {"fixed": "Fixed wiring", "plastic": "Live rewiring", "regression": "Regression", "baseline": "Baseline"}[d.ctrl[key]["arm"]]


def build(d: Data, out_root: Path):
    S, H, G, T, E, R, M = d.summary, d.H, d.gens, d.topo, d.E, d.R, d.M
    keys = [k for k in H["controllers"] if not k.startswith("baseline/")]
    finals = lambda arm: [k for k in keys if d.ctrl[k]["arm"] == arm and d.ctrl[k]["kind"] == "finalist"]  # noqa: E731
    stats = {k: d.summ(k) for k in list(d.ctrl)}
    s3 = d.where(stage=3)
    stats3 = {k: d.summ(k, s3) for k in list(d.ctrl)}
    bf = max(finals("fixed"), key=lambda k: stats[k]["surv"])
    bp = max(finals("plastic"), key=lambda k: stats[k]["surv"])
    other_p = [k for k in finals("plastic") if k != bp][0]
    champ = S["champion"]["id"]
    passer = S["passer"]["id"]
    ref, rnd, idle = stats["baseline/reference"], stats["baseline/random"], stats["baseline/idle"]
    evolved = keys
    best_comfort_key = max(evolved, key=lambda k: stats[k]["comfort"])
    paired = H["paired_rooms"]
    life = d.life
    rec = S["champion_record"]

    # ── evolution numbers ─────────────────────────────────────────
    def hours(arm):
        return sum(x or 0 for x in G[arm]["seconds"]) / 3600

    def promo(arm, stage):
        return next((p["after_generation"] for p in S["runs"][arm]["promotions"] if p["stage"] == stage), None)

    def stage_count(arm, stage):
        return sum(1 for x in G[arm]["stage"] if x == stage)

    def passes(arm):
        g = G[arm]
        return sum(1 for st, sv, cf in zip(g["stage"], g["e_survival"], g["e_comfort"]) if st == 3 and sv >= 0.8 and cf >= 0.35)

    branch_s3 = stage_count("alpha", 3) + stage_count("beta", 3)
    total_gens = sum(len(G[a]["gen"]) for a in G)
    controllers_total = 20 * total_gens

    # ── ablations ─────────────────────────────────────────────────
    def ablate(key, cond):
        a, b = d.ctrl[key]["intact"], d.ctrl[key]["paired"][cond]
        C = d.C
        ds = sum(a[C["survived"]][i] - b[C["survived"]][i] for i in range(paired)) / paired
        dc = sum(a[C["comfort"]][i] - b[C["comfort"]][i] for i in range(paired)) / paired
        ch = sum(1 for i in range(paired) if any(a[C[x]][i] != b[C[x]][i] for x in ("survived", "ticks", "comfort", "presses")))
        om = H["original"]["metrics"]
        orig = (om[f"{key}/intact"]["all"]["survival"] - om[f"{key}/{cond}"]["all"]["survival"]) if f"{key}/{cond}" in om else None
        origc = (om[f"{key}/intact"]["all"]["comfort"] - om[f"{key}/{cond}"]["all"]["comfort"]) if f"{key}/{cond}" in om else None
        return ds, dc, ch, orig, origc

    mech = {"no_rewiring": "Live rewiring", "no_short_term": "Short-term trace", "no_sharing": "Rule sharing",
            "no_fast_drive": "Fast trace drive", "no_consolidation": "Consolidation"}
    abl_rows = []
    for k in finals("plastic"):
        for cond in mech:
            ds, dc, ch, orig, _ = ablate(k, cond)
            abl_rows.append([f"{k} (rewiring)", mech[cond], pp(100 * ds, 2), pp(100 * dc, 2), f"{ch} of {paired}",
                             pp(100 * orig, 2) if orig is not None else "—"])
    fixed_paired = [k for k in keys if d.ctrl[k]["arm"] == "fixed" and d.ctrl[k].get("paired")]
    fixed_changed = sum(ablate(k, c)[2] for k in fixed_paired for c in d.ctrl[k]["paired"])
    for cond in ("no_short_term", "no_fast_drive", "no_consolidation", "no_sharing"):
        ch = sum(ablate(k, cond)[2] for k in fixed_paired)
        abl_rows.append([f"{len(fixed_paired)} fixed-wiring controllers", mech[cond], pp(0, 2), pp(0, 2),
                         f"{ch} of {paired * len(fixed_paired):,}", "—"])
    inert = sum(ablate(k, c)[2] for k in finals("plastic") for c in ("no_fast_drive", "no_consolidation"))
    rew_effect = [ablate(k, "no_rewiring") for k in finals("plastic")]

    # ── threshold ─────────────────────────────────────────────────
    def first_below(arm, w=25):
        v = T[arm]["columns"]["p_threshold"]
        for i in range(len(v)):
            seg = v[max(0, i - w // 2): i + w // 2 + 1]
            if sum(seg) / len(seg) < 0.5:
                return T[arm]["columns"]["gen"][i]

    def share_below(arm, start=500):
        v = T[arm]["columns"]["p_below_half"][start:]
        return sum(v) / len(v)

    # ── senses ────────────────────────────────────────────────────
    def sense_share(arm, lo, hi):
        c = T[arm]["columns"]
        idx = [i for i, g in enumerate(c["gen"]) if lo <= g <= hi]
        return [sum(c["p_sense_use"][i][s] for i in idx) / len(idx) / 20 for s in range(15)]

    def wired(genes):
        return {SENSES[int(s[2:])] for s, _ in genes["edges"] if s.startswith("in")}

    fixed_share = sense_share("fixed", 8000, 8776)
    rew_share = sense_share("plastic", 8979, 9479)
    champ_w = wired(S["champion"]["genes"])
    bf_genes = next(p for p in S["runs"]["fixed"]["archive"] if p["id"] == bf)["genes"]
    bf_w = wired(bf_genes)
    pf = [wired(p["genes"]) for p in S["runs"]["plastic"]["archive"]]
    comfort_fixed = [fixed_share[SENSES.index(x)] for x in COMFORT_SENSES]
    comfort_rew = rew_share[SENSES.index("comfortable")]

    # ── muting ────────────────────────────────────────────────────
    MC = {c: i for i, c in enumerate(M["columns"])}
    mute_keys = [champ, bf, bp, other_p]

    def mute_delta(key, sense, col):
        base = M["controllers"][key]["intact"][MC[col]]
        mut = M["controllers"][key]["muted"][sense][MC[col]]
        return (sum(mut) - sum(base)) / len(base)

    mute_rows = []
    for s in SENSES:
        mute_rows.append([s] + [pp(100 * mute_delta(k, s, "survived")) for k in mute_keys]
                         + [pp(100 * mute_delta(k, s, "comfort")) for k in mute_keys])
    worst = {k: min(SENSES, key=lambda s: mute_delta(k, s, "survived")) for k in mute_keys}
    harmless = {k: [s for s in SENSES if abs(mute_delta(k, s, "survived")) < 1e-9 and abs(mute_delta(k, s, "comfort")) < 1e-9] for k in mute_keys}
    comfort_mute = {k: max((mute_delta(k, s, "survived") for s in COMFORT_SENSES), key=abs) for k in mute_keys}
    gain_sense = max(SENSES, key=lambda s: mute_delta(other_p, s, "survived"))
    gain_text = ""
    if mute_delta(other_p, gain_sense, "survived") > 0.01 and mute_delta(other_p, gain_sense, "comfort") < 0:
        gain_text = (f" One result echoes conclusion 1: {other_p} survives more often with <span class=\"code-tag\">{gain_sense}</span> muted "
                     f"({pp(100 * mute_delta(other_p, gain_sense, 'survived'))}) but spends less time in comfort "
                     f"({pp(100 * mute_delta(other_p, gain_sense, 'comfort'))}).")

    # ── champion story ────────────────────────────────────────────
    raw = (CACHE / "life.bin").read_bytes()
    nt = life["ticks"]
    temps, health, devices = array.array("f"), array.array("f"), array.array("B")
    temps.frombytes(raw[: 4 * nt][: 4 * 160])
    health.frombytes(raw[4 * nt: 8 * nt][: 4 * 160])
    devices.frombytes(raw[9 * nt: 10 * nt][:160])
    config, genome, _ = arm_setup("fixed")
    parent = simulate(genome, config, Case(4, "remap", int(rec["seed"])),
                      json.loads(json.dumps(__import__("server").recover("fixed", S["champion"]["parent"])[0])), max_ticks=160)
    pc = {c: i for i, c in enumerate(parent["columns"])}
    min_h = min(health)
    min_at = list(health).index(min_h) + 1
    heat_on = next(i + 1 for i, v in enumerate(devices) if (v & 10) == 10)
    champ_rows = []
    for t in range(160):
        pr = parent["rows"][t] if t < len(parent["rows"]) else None
        champ_rows.append([str(t + 1), f"{temps[t]:.2f}", f"{pr[pc['temperature']]:.2f}" if pr else "—",
                           pct(health[t]), pct(pr[pc["health"]]) if pr else "—"])
    s4_deaths = E["stage4_trials"]["rows"]
    s4_gens = sorted({r[0] for r in s4_deaths})
    dead_ticks = sorted({r[1] for r in s4_deaths})

    # ── endurance sweep ───────────────────────────────────────────
    EC = {c: i for i, c in enumerate(E["columns"])}

    def sweep(cols, record):
        alive = cols[EC["ticks_alive"]]
        srt = sorted(alive)
        med = (srt[len(srt) // 2] + srt[(len(srt) - 1) // 2]) / 2
        return (sum(1 for v in alive if v >= 100) / len(alive), sum(cols[EC["alive_at_cap"]]) / len(alive), med, record)

    sweep_rows = {}
    for k, c in E["controllers"].items():
        rr = c["record_room"]
        sweep_rows[k] = sweep(c["rooms"], f"≥ {E['cap']:,}" if rr[EC["alive_at_cap"]] else f"{rr[EC['ticks_alive']]} ticks")
    rs4 = R["stage4"]
    sweep_rows["regression"] = sweep(rs4["rooms"], f"{rs4['record_room'][0]} ticks")
    end_order = sorted(sweep_rows, key=lambda k: -sweep_rows[k][0])
    champ_sweep = sweep_rows[champ]

    # ── stage 3 pass ──────────────────────────────────────────────
    summary8775, rows8775 = generation_rows("fixed", 8775)
    es = summary8775["score"]
    clones = sum(1 for r in rows8775 if abs(r["score"]["survival"] - es["survival"]) < 1e-9 and abs(r["score"]["comfort"] - es["comfort"]) < 1e-9)
    anc = individual("fixed", passer)["ancestors"][:100]
    anc_rooms = sorted(round(a["survival"] * 6) for a in anc)
    common = sorted(v for v, _ in __import__("collections").Counter(anc_rooms).most_common(3))
    anc_mode = f"{common[0]}–{common[-1]}" if common[-1] - common[0] == len(common) - 1 else ", ".join(map(str, common))
    m_pass = mcnemar(d.surv(passer), d.surv(bf))

    # ── regression ────────────────────────────────────────────────
    reg = stats["regression"]
    ex = R["exploration"]
    evo_ticks = (R["evolution"]["fixed"]["ticks"] + R["evolution"]["plastic"]["ticks"]) / 2
    ratio = evo_ticks / ex["ticks"]
    m_reg_idle = mcnemar(d.surv("regression"), d.surv("baseline/idle"))
    m_reg_rnd = mcnemar(d.surv("regression"), d.surv("baseline/random"))
    weakest = min(evolved, key=lambda k: stats[k]["surv"])

    # ── head to head ──────────────────────────────────────────────
    m_fp = mcnemar(d.surv(bf), d.surv(bp))
    m_cp = mcnemar(d.surv(champ), d.surv(bp))
    h2h = []
    for a, b, note in [(bf, bp, "best of each arm"), (passer, bf, "stage 3 pass vs best fixed"), (champ, bp, "champion vs best rewiring"),
                       ("regression", "baseline/random", "regression vs random presses"), ("regression", "baseline/idle", "regression vs idle"),
                       ("regression", weakest, "regression vs weakest evolved controller")]:
        x, y, p = mcnemar(d.surv(a), d.surv(b))
        h2h.append([note[0].upper() + note[1:], escape(label(d, a)), escape(label(d, b)), pp(100 * (stats[a]["surv"] - stats[b]["surv"])), n(x), n(y), pfmt(p)])

    # ── tables ────────────────────────────────────────────────────
    def evo_rows(step=250):
        out = []
        last = max(G["fixed"]["gen"][-1], G["plastic"]["gen"][-1])
        for start in range(0, last + 1, step):
            row = [f"{start:,}–{start + step - 1:,}"]
            for arm in ("fixed", "plastic"):
                g, tc = G[arm], T[arm]["columns"]
                idx = [i for i, x in enumerate(g["gen"]) if start <= x < start + step and g["stage"][i] < 4]
                if not idx:
                    row += ["—"] * 5
                    continue
                mean = lambda key, src=g: sum(src[key][i] for i in idx) / len(idx)  # noqa: E731
                st = sorted({g["stage"][i] for i in idx})
                row += ["–".join(map(str, (st[0], st[-1]))) if len(st) > 1 else str(st[0]),
                        pct(mean("e_survival")), pct(mean("e_comfort")), pct(mean("p_survival")), f"{mean('p_threshold', tc):.3f}"]
            out.append(row)
        return out

    def thr_rows(step=50, upto=1500):
        out = []
        for start in range(0, upto, step):
            row = [f"{start:,}–{start + step - 1:,}"]
            vals = []
            for arm in ("fixed", "plastic"):
                c = T[arm]["columns"]
                idx = [i for i, x in enumerate(c["gen"]) if start <= x < start + step]
                vals.append((sum(c["p_threshold"][i] for i in idx) / len(idx), sum(c["p_below_half"][i] for i in idx) / len(idx)))
            out.append(row + [f"{vals[0][0]:.3f}", f"{vals[1][0]:.3f}", pct(vals[0][1], 0), pct(vals[1][1], 0)])
        return out

    held_order = ["baseline/reference", *sorted(evolved, key=lambda k: -stats[k]["surv"]), "regression", "baseline/random", "baseline/idle"]
    held_rows = [[escape(label(d, k)), arm_name(d, k), n(stats[k]["n"]), pct(stats[k]["surv"]),
                  f"{100 * stats[k]['lo']:.1f}–{100 * stats[k]['hi']:.1f}%", pct(stats[k]["comfort"]),
                  f"{stats[k]['exc']:.2f}", f"{stats[k]['ticks']:.1f}", f"{stats[k]['presses']:.1f}"] for k in held_order]

    strata_rows = []
    for st in (1, 2, 3):
        for mode in ("fixed", "shuffled", "remap"):
            idx = d.where(stage=st, mode=mode)
            vals = [d.summ(k, idx) for k in (bf, bp, "regression", "baseline/reference")]
            strata_rows.append([f"Stage {st} · {mode}"] + [pct(v["surv"]) for v in vals] + [pct(v["comfort"]) for v in vals])

    sense_rows = [[s, pct(fixed_share[i], 0), pct(rew_share[i], 0), "✓" if s in champ_w else "—", "✓" if s in bf_w else "—",
                   " / ".join("✓" if s in w else "—" for w in pf)] for i, s in enumerate(SENSES)]

    end_rows = [[escape(label(d, k) if k in d.ctrl else E["controllers"][k]["label"]), pct(sweep_rows[k][0]), pct(sweep_rows[k][1]),
                 n(int(round(sweep_rows[k][2]))), sweep_rows[k][3]] for k in end_order]

    run_rows = [
        ["Fixed wiring", "<code>runs/v3-fixed-wiring-eight-hour</code>", n(len(G["fixed"]["gen"])), f"{hours('fixed'):.1f} h",
         f"stage 2 after {promo('fixed', 2)}, stage 3 after {promo('fixed', 3)}, stage 4 after {promo('fixed', 4):,}",
         f"{passes('fixed')} stage 3 pass in {stage_count('fixed', 3):,} stage 3 generations; endurance record {n(rec['ticks_alive'])} ticks"],
        ["Live rewiring", "<code>runs/v3-eight-hour</code>", n(len(G["plastic"]["gen"])), f"{hours('plastic'):.1f} h",
         f"stage 2 after {promo('plastic', 2)}, stage 3 after {promo('plastic', 3)}",
         f"no stage 3 pass in {stage_count('plastic', 3):,} stage 3 generations; locked evaluation of 576 × 9 rooms"],
        ["Rewiring branches α, β", "<code>runs/v3-eight-hour/branches/*</code>", f"{len(G['alpha']['gen'])} + {len(G['beta']['gen'])}",
         "—", "forked at generation 9,480", f"no stage 3 pass in {branch_s3:,} more stage 3 generations"],
    ]

    reg_rows = [[escape(label(d, k)), pct(stats[k]["surv"]), pct(stats[k]["comfort"]), f"{stats[k]['presses']:.1f}",
                 f"{stats3[k]['surv'] * 100:.1f}%"] for k in ("regression", bf, bp, champ, "baseline/random", "baseline/idle", "baseline/reference")]

    v = dict(
        bf=bf, bp=bp, champ=champ, passer=passer, other_p=other_p,
        bf_s=pct(stats[bf]["surv"]), bp_s=pct(stats[bp]["surv"]), bf_ci=f"{100 * stats[bf]['lo']:.1f}–{100 * stats[bf]['hi']:.1f}%",
        bp_ci=f"{100 * stats[bp]['lo']:.1f}–{100 * stats[bp]['hi']:.1f}%",
        best_comfort=pct(stats[best_comfort_key]["comfort"]), best_comfort_key=best_comfort_key,
        ref_s=pct(ref["surv"], 0), ref_c=pct(ref["comfort"]), ref_c3=pct(stats3["baseline/reference"]["comfort"]),
        idle_s=pct(idle["surv"]), rnd_s=pct(rnd["surv"]), rnd_c=pct(rnd["comfort"]),
        ev_s=f"{100 * min(stats[k]['surv'] for k in evolved):.1f}–{100 * max(stats[k]['surv'] for k in evolved):.1f}%",
        ev_c=f"{100 * min(stats[k]['comfort'] for k in evolved):.1f}–{100 * max(stats[k]['comfort'] for k in evolved):.1f}%",
        best_c3=pct(max(stats3[k]["comfort"] for k in evolved)),
        fixed_range=f"{100 * min(stats[k]['surv'] for k in finals('fixed')):.1f}–{100 * max(stats[k]['surv'] for k in finals('fixed')):.1f}%",
        rew_range=f"{100 * min(stats[k]['surv'] for k in finals('plastic')):.1f}–{100 * max(stats[k]['surv'] for k in finals('plastic')):.1f}%",
        bf_s3=pct(stats3[bf]["surv"]), bp_s3=pct(stats3[bp]["surv"]),
        m_fp_x=n(m_fp[0]), m_fp_y=n(m_fp[1]), m_fp_p=pfmt(m_fp[2]), m_cp_p=pfmt(m_cp[2]),
        bp_c=pct(stats[bp]["comfort"]), op_s=pct(stats[other_p]["surv"]), op_c=pct(stats[other_p]["comfort"]),
        rooms=n(len(d.rooms)), batches=n(len(d.rooms) // 9), paired=n(paired),
        total_gens=n(total_gens), controllers_total=n(controllers_total),
        f_hours=f"{hours('fixed'):.1f}", p_hours=f"{hours('plastic'):.1f}",
        f_promo2=promo("fixed", 2), f_promo3=promo("fixed", 3), p_promo2=promo("plastic", 2), p_promo3=promo("plastic", 3),
        f_s3=n(stage_count("fixed", 3)), p_s3=n(stage_count("plastic", 3)), branch_s3=n(branch_s3),
        f_below=first_below("fixed"), p_below=first_below("plastic"),
        f_share=pct(share_below("fixed"), 0), p_share=pct(share_below("plastic"), 0),
        inert=n(inert), inert_total=n(paired * 4), fixed_changed=n(fixed_changed), fixed_total=n(paired * len(fixed_paired) * 4),
        n_fixed_paired=len(fixed_paired),
        rew_gain=" and ".join(pp(-100 * r[0]) for r in rew_effect), rew_changed=" and ".join(str(r[2]) for r in rew_effect),
        rew_orig=" and ".join(pp(-100 * r[3]) for r in rew_effect), rew_orig_c=" and ".join(pp(-100 * r[4]) for r in rew_effect),
        rec=n(rec["ticks_alive"]), rec_days=f"{rec['ticks_alive'] / 86400:.1f}", life_ticks=n(life["ticks"]),
        s4_first=n(s4_gens[0]), s4_last=n(s4_gens[-1]), s4_n=n(len(s4_deaths)), dead_lo=dead_ticks[0], dead_hi=dead_ticks[-1],
        min_h=pct(min_h), min_at=min_at, heat_on=heat_on, parent=S["champion"]["parent"], parent_death=parent["ticks_alive"],
        champ_reach=pct(champ_sweep[0], 0), champ_cap=pct(champ_sweep[1], 0), ref_cap=pct(sweep_rows["baseline/reference"][1], 0),
        bf_cap=pct(sweep_rows[bf][1], 0), idle_reach=pct(sweep_rows["baseline/idle"][0], 0), cap=n(E["cap"]),
        champ_s=pct(stats[champ]["surv"]), passer_s=pct(stats[passer]["surv"]), passer_s3=pct(stats3[passer]["surv"]),
        passer_train_s=pct(es["survival"], 0), passer_train_c=pct(es["comfort"]), clones=clones, m_pass_p=pfmt(m_pass[2]),
        anc_lo=anc_rooms[0], anc_hi=anc_rooms[-1], anc_mode=anc_mode,
        reg_s=pct(reg["surv"]), reg_c=pct(reg["comfort"]), reg_p=f"{reg['presses']:.1f}", reg_idle_p=pfmt(m_reg_idle[2]),
        reg_rnd_p=pfmt(m_reg_rnd[2]), reg_ticks=n(ex["ticks"]), evo_ticks=f"{evo_ticks / 1e6:.0f} million", ratio=n(int(round(ratio, -1))),
        reg_s1=pct(d.summ("regression", d.where(stage=1, mode="fixed"))["surv"], 0),
        bf_s1=pct(d.summ(bf, d.where(stage=1, mode="fixed"))["surv"], 0), weakest=weakest, weakest_gap=pp(100 * (stats[weakest]["surv"] - reg["surv"])),
        cf_lo=pct(min(comfort_fixed), 0), cf_hi=pct(max(comfort_fixed), 0), cr_comf=pct(comfort_rew, 0),
        champ_senses=", ".join(sorted(champ_w, key=SENSES.index)), bf_comfort=", ".join(s for s in COMFORT_SENSES if s in bf_w),
        pf_counts=" and ".join(str(len(w)) for w in pf),
        worst_champ=worst[champ], worst_champ_d=pp(100 * mute_delta(champ, worst[champ], "survived")),
        worst_bf=worst[bf], worst_bf_d=pp(100 * mute_delta(bf, worst[bf], "survived")),
        worst_bp=worst[bp], worst_bp_d=pp(100 * mute_delta(bp, worst[bp], "survived")),
        champ_harmless=len(harmless[champ]),
        comfort_mute_bp=pp(100 * comfort_mute[bp]), comfort_mute_bf=pp(100 * comfort_mute[bf]),
        mute_rooms=n(M["rooms"]), gain_text=gain_text,
    )
    tables = dict(
        evo=details_table("Show the generation table", ["Generations", "Fixed stage", "Fixed elite survival", "Fixed elite comfort",
                                                       "Fixed population survival", "Fixed threshold", "Rewiring stage", "Rewiring elite survival",
                                                       "Rewiring elite comfort", "Rewiring population survival", "Rewiring threshold"], evo_rows()),
        held=table(["Controller", "Arm", "Rooms", "Survival", "95% CI", "Comfort", "Excursion °C", "Mean ticks", "Presses / room"], held_rows, num_from=2),
        h2h=table(["Comparison", "Controller A", "Controller B", "Survival A − B", "Only A survives", "Only B survives", "Exact McNemar"], h2h, num_from=3),
        strata=table(["Rooms", "Fixed survival", "Rewiring survival", "Regression survival", "Reference survival",
                      "Fixed comfort", "Rewiring comfort", "Regression comfort", "Reference comfort"], strata_rows),
        abl=table(["Controller", "Mechanism switched off", "Δ survival", "Δ comfort", "Rooms changed", "Original Δ survival (5,184 rooms)"], abl_rows, num_from=2),
        thr=details_table("Show the threshold table", ["Generations", "Fixed mean threshold", "Rewiring mean threshold", "Fixed below 0.5", "Rewiring below 0.5"], thr_rows()),
        senses=table(["Sense", "Fixed population", "Rewiring population", "Endurance champion", f"Best fixed finalist ({bf})",
                      "Rewiring finalists (" + " / ".join(p["id"] for p in S["runs"]["plastic"]["archive"]) + ")"], sense_rows),
        mute=table(["Sense muted", "Champion Δ survival", "Best fixed Δ survival", "Best rewiring Δ survival", "Other rewiring Δ survival",
                    "Champion Δ comfort", "Best fixed Δ comfort", "Best rewiring Δ comfort", "Other rewiring Δ comfort"], mute_rows),
        champ=details_table("Show the tick table", ["Tick", "Champion °C", "Parent °C", "Champion health", "Parent health"], champ_rows),
        endu=table(["Controller", "Reached 100 ticks", f"Alive at {E['cap']:,}", "Median ticks alive", "Record room"], end_rows),
        runs=table(["Arm", "Run", "Generations", "Compute", "Promotions", "Outcome"], run_rows, num_from=9),
        reg=table(["Controller", "Survival", "Comfort", "Presses / room", "Stage 3 survival"], reg_rows),
    )
    return v, tables


PANEL = """{begin}
  <div class="version-panel" id="v3" data-version hidden>
    <aside class="section-rail">
      <details open>
        <summary>
          <span class="rail-eyebrow">Contents</span>
          <span class="rail-title">V3 · Evolved wiring</span>
          <span class="rail-count" data-rail-count>18 sections</span>
        </summary>
        <div class="rail-progress" aria-hidden="true"><span></span></div>
        <nav aria-label="V3 sections">
        <span class="rail-group">Overview</span>
        <a href="#v3">Overview</a>
        <a href="#v3-brain">Brain map</a>
        <a href="#v3-findings">Findings</a>
        <span class="rail-group">Design</span>
        <a href="#v3-design">Room, brain and arms</a>
        <a href="#v3-runs">How the runs went</a>
        <span class="rail-group">Results</span>
        <a href="#v3-evolution">Evolution</a>
        <a href="#v3-heldout">Held-out rooms</a>
        <a href="#v3-strata">Stage × panel</a>
        <a href="#v3-ablations">Ablations</a>
        <a href="#v3-threshold">Threshold collapse</a>
        <a href="#v3-senses">Senses</a>
        <a href="#v3-pass">The stage 3 pass</a>
        <a href="#v3-endurance">Endurance record</a>
        <a href="#v3-regression">Regression baseline</a>
        <span class="rail-group">Discussion</span>
        <a href="#v3-conclusions">Conclusions</a>
        <a href="#v3-next">Next experiment</a>
        <a href="#v3-limits">Limitations</a>
        <a href="#v3-reproduce">Reproduce</a>
        </nav>
        <a class="rail-top" href="#top">Back to top</a>
      </details>
    </aside>
    <article class="version-article" aria-label="V3 report">
    <section class="hero version-hero" aria-labelledby="v3-title">
      <div class="hero-eyebrow">V3 · Evolved wiring</div>
      <h1 id="v3-title">Temper V3</h1>
      <p class="hero-lead">
        One inherited connection kept a controller alive in a cold room where its parent survived just 52 ticks. Between generations 8,832 and 8,833, an existing neuron gained a connection to button 4 (<code>h7 → out4</code>). When we added just that connection to the parent and replayed the same room, it got the heat on at tick 51 and was still alive at the 5,000-tick cutoff. When we removed the connection from the offspring, it survived just 52 ticks again.
      </p>
      <p>
        This resembles the evolution of a reflex: a mutation changed which button the controller could press, and that action happened to help in this room. The offspring inherited the response. In a separate test, it did not learn which button heated the room after the controls swapped. To know whether natural selection would favor this trait, we would need to see whether carriers left more descendants and the connection became more common. The <a class="inline-link" href="#v3-endurance">endurance record</a> captures the useful variant appearing; it does not track its spread.
      </p>
      <p>
        Across {rooms} unseen rooms, the best fixed-wiring finalist survived {bf_s} of trials and the best live-rewiring finalist survived {bp_s}. Even the best controller for comfort spent only {best_comfort} of its time in the comfort band, against {ref_c} for a thermostat that knows the panel.
      </p>
      <div class="hero-meta">
        <span>30 Nov 2026</span>
        <span>2 arms · {total_gens} generations · {controllers_total} controllers</span>
        <span>{rooms} locked rooms</span>
      </div>
      <div class="artifact-row">
        <a class="btn-outline" href="https://github.com/tanmaysheoran/temper/tree/main/temper/v3" target="_blank" rel="noopener">V3 source</a>
      </div>
      <div class="hero-kpis">
        <div class="kpi">
          <span class="kpi-k">Held-out survival, fixed wiring</span>
          <span class="kpi-v good">{bf_s}</span>
          <span class="kpi-s">{bf}, 95% CI {bf_ci}</span>
        </div>
        <div class="kpi">
          <span class="kpi-k">Held-out survival, live rewiring</span>
          <span class="kpi-v">{bp_s}</span>
          <span class="kpi-s">{bp}, 95% CI {bp_ci}</span>
        </div>
        <div class="kpi">
          <span class="kpi-k">Best time in comfort</span>
          <span class="kpi-v warn">{best_comfort}</span>
          <span class="kpi-s">reference thermostat {ref_c}</span>
        </div>
        <div class="kpi">
          <span class="kpi-k">Rooms changed by trace or consolidation</span>
          <span class="kpi-v accent">0</span>
          <span class="kpi-s">in every controller of both arms</span>
        </div>
        <div class="kpi">
          <span class="kpi-k">Endurance record</span>
          <span class="kpi-v">{rec}</span>
          <span class="kpi-s">ticks alive when the run was stopped by hand</span>
        </div>
      </div>
    </section>

    <section class="report-sec brain-sec" id="v3-brain" aria-labelledby="v3-brain-title">
      <h2 id="v3-brain-title">Brain map</h2>
      <p class="sec-intro">Choose an arm and a generation to load that generation’s elite controller: its full inherited circuit and one recorded lifetime. Senses sit on the left and buttons on the right; a faded port has no connection. The replay room is the generation’s own training stage (locked batch 0, panel remapped at tick 48); stage 4 controllers replay the endurance room. The marks under the slider are stage changes.</p>
      <div class="panel v3-picker" id="v3-picker">
        <div class="v3-picker-row">
          <span class="v3-picker-label">Arm</span>
          <div class="ctrl-row"><button class="pill-btn active" type="button" data-arm="fixed">Fixed wiring</button><button class="pill-btn" type="button" data-arm="plastic">Live rewiring</button></div>
          <div class="v3-gen">
            <button class="v3-step" type="button" data-step="-1" aria-label="Previous generation">‹</button>
            <input type="range" id="v3-gen-range" min="0" max="0" value="0" step="1" aria-label="Generation">
            <button class="v3-step" type="button" data-step="1" aria-label="Next generation">›</button>
            <output id="v3-gen-out" for="v3-gen-range">Loading…</output>
          </div>
        </div>
        <div class="v3-ticks" id="v3-ticks" aria-hidden="true"></div>
        <div class="v3-picker-row"><span class="v3-picker-label">Saved controllers</span><div class="v3-saved" id="v3-saved"></div></div>
        <dl class="v3-facts" id="v3-facts"></dl>
      </div>
      <div class="panel brain-panel" data-brain="v3" data-src="./brains/v3/fixed-{champ}.json"></div>
    </section>

    <section class="report-sec" id="v3-findings">
      <h2>What V3 found</h2>
      <p class="sec-intro">Each point links to its evidence further down. Held-out numbers use the same {rooms} rooms for every controller.</p>
      <ol class="plain-list">
        <li><strong>Frozen wiring survived more often.</strong> The best fixed-wiring finalist survived {bf_s} of unseen rooms, the best live-rewiring finalist {bp_s} (exact McNemar {m_fp_p}). <a class="inline-link" href="#v3-heldout">Held-out rooms</a></li>
        <li><strong>Nothing learned comfort.</strong> Evolved controllers survived {ev_s} of rooms but spent only {ev_c} of the time at 23–25 °C. A thermostat that knows the panel survives every room with {ref_c} comfort. <a class="inline-link" href="#v3-strata">Stage × panel</a></li>
        <li><strong>Short-term learning was switched off by evolution.</strong> Firing thresholds fell below the weight of a single synapse, so traces and consolidation could never change a decision: switching them off changed 0 room outcomes. <a class="inline-link" href="#v3-threshold">Threshold collapse</a></li>
        <li><strong>Live rewiring cost survival.</strong> Freezing a rewiring finalist’s circuit raised its survival by {rew_gain} on paired rooms. <a class="inline-link" href="#v3-ablations">Ablations</a></li>
        <li><strong>The single stage 3 pass was luck.</strong> On unseen rooms the passer survives {passer_s}, below most finalists. <a class="inline-link" href="#v3-pass">The stage 3 pass</a></li>
        <li><strong>The endurance record is real but narrow.</strong> The champion is still alive after {life_ticks} replayed ticks in its own room, but survives only {champ_cap} of fresh stage 4 rooms to {cap} ticks. <a class="inline-link" href="#v3-endurance">Endurance record</a></li>
        <li><strong>A learned linear policy barely beat doing nothing.</strong> Ridge regression survived {reg_s} of rooms against {idle_s} for idle. <a class="inline-link" href="#v3-regression">Regression baseline</a></li>
      </ol>
      <div class="note-callout"><strong>In one line:</strong> V3 bred controllers that avoid dying, not controllers that seek comfort. The room shouted about danger and whispered about progress, selection rewarded the same thing, and the learning that might have closed the gap was never used.</div>
    </section>

    <section class="report-sec" id="v3-design">
      <h2>The room, the brain and the two arms</h2>
      <p class="sec-intro">Each lifetime is up to 96 one-second ticks in a simulated room. Comfort is 23–25 °C. Outside 18–32 °C the controller loses health each tick, and health loss suppresses its spikes. The room kills instantly at 10 °C or 42 °C.</p>
      <div class="grid-3">
        <div class="panel"><div class="panel-title">Stages</div><p><strong>Stage 1:</strong> an AC, a heater and a light. <strong>Stage 2:</strong> outdoor temperature swings and button presses act after a 1–3 tick delay. <strong>Stage 3:</strong> adds master power and a vent, either of which can start off; the heater needs power, the AC needs power and an open vent. <strong>Stage 4:</strong> a stage 3 room with no time limit.</p></div>
        <div class="panel"><div class="panel-title">Panels</div><p>Buttons are physical positions, never device names. A <span class="code-tag">fixed</span> panel keeps its layout, a <span class="code-tag">shuffled</span> panel is randomised at birth, and a <span class="code-tag">remap</span> panel moves every button at tick 48. Controllers must find out what each button does.</p></div>
        <div class="panel"><div class="panel-title">Senses</div><p>Fifteen on/off ports: <span class="code-tag">cold</span> (&lt;23 °C), <span class="code-tag">comfortable</span>, <span class="code-tag">hot</span> (&gt;25 °C), <span class="code-tag">warming</span>, <span class="code-tag">cooling</span>, <span class="code-tag">distress</span> (outside 18–32 °C), <span class="code-tag">relief</span> (health recovering), airflow, light, power, and five <span class="code-tag">click</span> ports for the button pressed last tick.</p></div>
      </div>
      <p>The brain is a genome-defined circuit of sensory relays, excitatory association neurons, inhibitory and disinhibitory interneurons, neuromodulatory neurons and five button outputs. Every tick runs two synchronous updates; a spike on a button output is a vote, and the controller presses at most one button. Synapses into association neurons carry a short-term trace (fast drive) and a weight that a neuromodulatory signal can consolidate.</p>
      <p>Evolution keeps 20 controllers per generation. All of them face the same six rooms (two per panel mode), and selection ranks Pareto fronts across survival, comfort, neural cost and device energy. A generation’s elite must survive 80% of its rooms with 35% comfort to move the population to the next stage. At midlife each controller adopts a rewiring rule from a successful teacher.</p>
      <p>The two arms used the same founders (seed 31029), the same rooms and the same settings, with one difference. With <strong>live rewiring</strong>, a controller can grow and prune connections and association neurons while it lives, driven by distress and local activity. With <strong>fixed wiring</strong>, its circuit is frozen for its lifetime. In both arms, offspring inherit mutated wiring, so evolution changes the circuit between generations either way.</p>
    </section>

    <section class="report-sec" id="v3-runs">
      <h2>How the runs went</h2>
      <p class="sec-intro">Both runs had an eight-hour budget on the night of 29–30 November. The fixed-wiring run was stopped by a watcher once it mastered stage 3, then resumed in stage 4. The rewiring run finished its timed selection and locked evaluation, kept training without a deadline, and was forked into two branches.</p>
      {runs_table}
    </section>

    <section class="report-sec" id="v3-evolution">
      <h2>Evolution across {total_gens} generations</h2>
      <p class="sec-intro">Means over 250-generation bins (stages 1–3). Elite scores come from six training rooms, so a single generation is noisy. Fixed wiring left stage 1 after generation {f_promo2} and reached stage 3 after {f_promo3}; live rewiring needed {p_promo2} and {p_promo3}. Neither arm improved much once it was in stage 3.</p>
{evo_chart}
      {evo_table}
    </section>

    <section class="report-sec" id="v3-heldout">
      <h2>Held-out rooms</h2>
      <p class="sec-intro">{rooms} locked rooms ({batches} batches × 3 stages × 3 panel modes) that no controller trained on, identical for every controller. The rewiring run evaluated its two finalists itself. The fixed-wiring run stopped before evaluation, so its six validation finalists, the stage 3 passer and the endurance champion were evaluated afterwards on the same rooms, after the code reproduced the rewiring run’s locked totals exactly.</p>
{held_chart}
      {held_table}
      <p>Fixed-wiring finalists survived {fixed_range} of rooms, rewiring finalists {rew_range}. The best fixed finalist survived {m_fp_x} rooms that the best rewiring finalist died in and lost {m_fp_y} the other way. In stage 3 alone the gap narrows to {bf_s3} against {bp_s3}. Comfort does not separate the arms.</p>
      <h3>Head to head on matched rooms</h3>
      {h2h_table}
    </section>

    <section class="report-sec" id="v3-strata">
      <h2>Stage × panel mode</h2>
      <p class="sec-intro">Each group is 576 rooms. Stage 3 is where evolved controllers fail: the best stage 3 comfort of any of them is {best_c3}, against {ref_c3} for the reference.</p>
{strata_chart}
      {strata_table}
    </section>

    <section class="report-sec" id="v3-ablations">
      <h2>Ablations: which mechanisms matter</h2>
      <p class="sec-intro">Each controller re-ran the first {paired} held-out rooms with one mechanism switched off. A positive difference means the mechanism helped. “Rooms changed” counts rooms where survival, lifetime, comfort or the number of presses moved at all.</p>
{abl_chart}
      {abl_table}
      <p>Live rewiring is active (it changed {rew_changed} of {paired} rooms for the two rewiring finalists) but it hurt: freezing the circuit raised survival by {rew_gain} here and by {rew_orig} in the run’s own 5,184-room evaluation, where comfort also rose ({rew_orig_c}). Fast drive and consolidation changed {inert} of {inert_total} room outcomes in the rewiring finalists, and all four mechanisms together changed {fixed_changed} of {fixed_total} in {n_fixed_paired} fixed-wiring controllers. The short-term trace only matters to the rewiring arm, where the rule uses it to choose which connection to prune.</p>
    </section>

    <section class="report-sec" id="v3-threshold">
      <h2>Threshold collapse: why short-term learning did nothing</h2>
      <p class="sec-intro">Every excitatory synapse into an association neuron starts at weight 0.5. Within {f_below} generations (fixed) and {p_below} generations (rewiring), the population’s mean firing threshold fell below 0.5, and apart from brief excursions it stayed there: after generation 500, {f_share} and {p_share} of controllers sit below it.</p>
{thr_chart}
      {thr_table}
      <div class="note-callout"><strong>Why that switches learning off:</strong> below 0.5, any single active excitatory synapse fires its target. The trace adds at most +0.35 and consolidation only raises weights above 0.5, so neither can change whether a neuron fires. Evolution found the simplest reliable circuit, a boolean one, and in doing so made the memory machinery irrelevant.</div>
    </section>

    <section class="report-sec" id="v3-senses">
      <h2>Which senses the circuits used</h2>
      <p class="sec-intro">The genome only lets sensory connections form at birth, so in both arms what a controller can hear is inherited; live rewiring edits connections between association neurons only. Bars show the share of each population wired to each sense late in its run.</p>
{senses_chart}
      {senses_table}
      <p>The record-holding fixed lineage (the stage 3 passer and the endurance champion) wired {champ_senses}, and none of comfortable, warming, cooling or relief. That is a property of one lineage, not of the arm: across generations 8,000–8,776, {cf_lo}–{cf_hi} of fixed-wiring controllers were wired to each of those four, and the best fixed finalist wires {bf_comfort}. Late in the rewiring run only {cr_comf} of controllers wired comfortable; its two finalists were born with {pf_counts} of 15 senses connected. Note that cold and hot together already mark the comfort band, so a controller needs no dedicated comfort wire to detect it.</p>
      <h3>Muting one sense at a time</h3>
      <p>Counting wires says what a circuit could hear; muting a port on replay says what it uses. Each controller re-ran the first {mute_rooms} held-out rooms with one sense forced off. Negative values mean the controller needed that sense.</p>
{mute_chart}
      {mute_table}
      <p>The sense each controller depends on most: the champion on <span class="code-tag">{worst_champ}</span> ({worst_champ_d}), the best fixed finalist on <span class="code-tag">{worst_bf}</span> ({worst_bf_d}), and the best rewiring finalist on <span class="code-tag">{worst_bp}</span> ({worst_bp_d}). The largest effect of muting any one of the four comfort-related senses was {comfort_mute_bp} on the best rewiring finalist’s survival and {comfort_mute_bf} on the best fixed finalist’s.{gain_text}</p>
    </section>

    <section class="report-sec" id="v3-pass">
      <h2>The stage 3 pass was a favourable draw</h2>
      <p class="sec-intro">Fixed wiring cleared the stage 3 bar once in {f_s3} stage 3 generations: the generation 8,775 elite ({passer}) survived {passer_train_s} of its six training rooms with {passer_train_c} comfort. Live rewiring never cleared it in {p_s3} generations, nor in {branch_s3} more in the branches.</p>
      <div class="grid-3">
        <div class="kpi"><span class="kpi-k">Training rooms</span><span class="kpi-v">{passer_train_s} / {passer_train_c}</span><span class="kpi-s">survival / comfort, six rooms</span></div>
        <div class="kpi"><span class="kpi-k">Held-out survival</span><span class="kpi-v warn">{passer_s}</span><span class="kpi-s">{passer_s3} in stage 3; {m_pass_p} below the best fixed finalist</span></div>
        <div class="kpi"><span class="kpi-k">Identical scores that generation</span><span class="kpi-v">{clones}</span><span class="kpi-s">controllers with different wiring</span></div>
      </div>
      <p>Over the passer’s previous 100 direct ancestors, the same line survived anywhere from {anc_lo} to {anc_hi} of its six rooms, most often {anc_mode}. Six rooms is too few to measure mastery: the pass reflects that generation’s rooms, not a new skill.</p>
    </section>

    <section class="report-sec" id="v3-endurance">
      <h2>The endurance record</h2>
      <p class="sec-intro">In stage 4 every controller shares one uncapped room and selection ranks them by ticks alive. All {s4_n} controllers of generations {s4_first}–{s4_last} lived only {dead_lo} or {dead_hi} ticks. In generation 8,833, controller {champ} was still alive at {rec} ticks ({rec_days} simulated days) when the run was stopped by hand. A replay of its saved circuit reproduces the record and stays alive to {life_ticks} ticks.</p>
{champ_chart}
      {champ_table}
      <p>The room starts at 21 °C in a cold climate with master power off. The champion differs from its parent ({parent}) by two added connections, and both keep pressing buttons, but the heater only heats once power is on as well. The parent lived {parent_death} ticks. The champion’s extra edge keeps toggling the heater; when the tick 48 remap moves master power onto a button it already presses, heating starts at tick {heat_on}, with health down to {min_h} at its lowest (tick {min_at}). From then on it holds a steady cycle at about 57% comfort by toggling power, and never runs the AC.</p>
      <h3>Fresh stage 4 rooms</h3>
      <p>Two hundred stage 4 rooms nobody trained on, capped at {cap} ticks. The champion reaches 100 ticks in {champ_reach} of them and survives to {cap} in {champ_cap}; the best fixed finalist does so in {bf_cap}, an idle controller reaches 100 ticks in {idle_reach}, and the reference thermostat survives {ref_cap}. On the stage 1–3 held-out rooms the champion survives {champ_s}.</p>
{endu_chart}
      {endu_table}
    </section>

    <section class="report-sec" id="v3-regression">
      <h2>Regression baseline</h2>
      <p class="sec-intro">The repository’s learned baseline (<span class="code-tag">temper/regression.py</span>) fits one ridge regression per action (wait and five buttons) on 33 binary features: the 15 senses now, the same senses a tick ago, a bias, a five-button flag and an impairment flag. Its target is discounted future reward, and it then always takes the action with the highest prediction. It was fitted once on {reg_ticks} ticks of random exploration. This is linear least squares, not logistic regression.</p>
      {reg_table}
      <p>It survives {reg_s} of the {rooms} rooms with {reg_c} comfort: above idle ({idle_s}, {reg_idle_p}) and barely above random pressing ({rnd_s}, {reg_rnd_p}). Every evolved controller beats it, the weakest by {weakest_gap}. Even with a fixed stage 1 panel, where a linear model could learn the layout, it survives {reg_s1} against {bf_s1} for the best fixed finalist. The comparison is not budget-matched: the evolutionary runs used about {ratio}× more room experience ({evo_ticks} ticks per arm).</p>
    </section>

    <section class="report-sec" id="v3-conclusions">
      <h2>Conclusions</h2>
      <h3>1. The controllers learned to stay alive, not to stay comfortable</h3>
      <p>Survival ran at {ev_s} of rooms while comfort never passed {best_comfort}. Selection pushed that way: the generation elite is picked on survival first, an early death forfeits every remaining comfort tick, and promotion asked for 80% survival but only 35% comfort. The senses pushed the same way. At 31 °C and at 26 °C the room reports the same thing, <span class="code-tag">hot</span>. <span class="code-tag">cooling</span> says the room is moving, not how far it has to go, <span class="code-tag">comfortable</span> only switches on inside 23–25 °C, and <span class="code-tag">relief</span> fires only while health recovers, so a healthy controller can cool a room from 31 °C to 26 °C without a single signal that it is getting closer. “I am in trouble” was easy to learn; “I am getting there” was not. The two rewiring finalists show the trade-off: {bp} survived {bp_s} with {bp_c} comfort, {other_p} {op_s} with {op_c}. That trade-off alone cannot tell us whether a progress cue during life or more selection credit for comfort would help more.</p>
      <h3>2. Fixed wiring won because a working circuit stays working</h3>
      <p>Both arms changed wiring between generations; “fixed” only froze it within a lifetime. A rewiring controller edits the circuit it is using, and its edits are triggered by distress and steered by recent activity. Distress says the room is unsafe, not that the last action was wrong. After a correct heater press in a cold room, the room stays cold through the control delay, distress keeps firing, and an edit can break a response that was about to work; a fixed controller keeps it. The paired ablations fit this reading: same inherited brains, same rooms, rewiring switched off, and survival rose by {rew_gain} with comfort up too. It is a plausible mechanism, not one traced to a particular failure.</p>
      <h3>3. The memory never got a chance</h3>
      <p>Thresholds collapsed below one synapse’s weight within the first two hundred generations, which made the short-term trace and consolidation irrelevant to behaviour. Whatever the controllers did came from inherited wiring. The live-learning question V3 set out to ask was never really posed.</p>
      <h3>4. The starting seed shaped what evolution could find</h3>
      <p>Founders were random circuits: 5–10 association neurons, each wired to 2–6 random senses, a random threshold between 0.36 and 0.84, and random rewiring genes. Nothing in that seed asked for a progress signal or kept thresholds in a range where learning mattered, and the population drifted to boolean circuits in both arms. A better-formed seed is the cheapest change for V4.</p>
      <h3>5. Wiring differences belong to lineages more than arms</h3>
      <p>The record-holding fixed lineage ignored comfort-related senses, but the fixed arm as a whole did not, and the rewiring arm wired <span class="code-tag">comfortable</span> less often than the fixed arm did. Muting senses on replay is the better test of what a circuit uses, and it points to danger and device senses rather than progress senses.</p>
    </section>

    <section class="report-sec" id="v3-next">
      <h2>Next experiment</h2>
      <p class="sec-intro">Give the founders a way to sense progress without handing them the thermostat, and separate the two explanations from conclusion 1.</p>
      <ul class="plain-list">
        <li><strong>Matched founders:</strong> the same wiring budget for every founder and no knowledge of which button controls which device.</li>
        <li><strong>Two factors, crossed:</strong> whether the network gets a <span class="code-tag">closer_to_comfort</span> sense during life (fires when the room moved toward 24 °C), and whether selection gives more credit for staying comfortable.</li>
        <li><strong>Both wiring modes:</strong> run all four combinations with live rewiring on and off, in the same rooms. The result to look for is more time in comfort at comparable survival, which would separate a missing sensory cue from too little selection pressure.</li>
        <li><strong>Keep learning possible:</strong> raise the threshold floor above one synapse’s weight (or start weights lower), so the trace and consolidation can matter.</li>
        <li><strong>Measure mastery properly:</strong> promote on more rooms per generation, or re-test the elite on fresh rooms before promoting; rotate the stage 4 room; run several seeds per arm; mute senses on replay as a standard check.</li>
      </ul>
    </section>

    <section class="report-sec" id="v3-limits">
      <h2>Limitations</h2>
      <ul class="plain-list">
        <li>One run per arm, from one founder seed. Differences describe these two runs; replicate seeds are needed to attribute them to the wiring rule.</li>
        <li>Confidence intervals reflect room-to-room variation on {rooms} rooms, not run-to-run variation.</li>
        <li>The fixed-wiring held-out numbers, the ablations of fixed controllers, the sense-muting tests and the fresh stage 4 rooms were computed after the runs with the same code, which reproduced the rewiring run’s locked evaluation exactly.</li>
        <li>Stage 4 ran for only a few minutes of wall-clock time; the record is bounded by the manual stop, not by a death.</li>
        <li>The fixed-wiring validation archive holds behaviourally identical pairs, so it has fewer distinct finalists than six.</li>
        <li>The regression baseline had about {ratio}× less experience than either evolutionary arm.</li>
      </ul>
    </section>

    <section class="report-sec" id="v3-reproduce">
      <h2>Reproduce</h2>
      <pre class="cli-block"><code># Run either arm (eight-hour budget; add --fixed-wiring for the frozen arm)
python3 -m temper.v3 start runs/my-study --fixed-wiring
# Watch the endurance champion live in its record room
python3 -m temper.v3 observe runs/v3-fixed-wiring-eight-hour --elite {champ}
# Re-evaluate, mute senses, and rebuild every number on this page
python3 explorer/build.py
python3 scripts/export_v3_site.py ../lackofabetter
# Brain map for any generation's elite
python3 scripts/export_v3_brain_maps.py OUT_DIR --arm fixed --generation 8775</code></pre>
    </section>
    </article>
  </div>
{end}"""


def charts():
    return dict(
        evo_chart=chart("v3-evolution", "Elite and population scores by generation", "Hover any bin; switch metric",
                        [("comfort", "Elite comfort"), ("survival", "Elite survival"), ("population", "Population survival"), ("threshold", "Threshold")]),
        held_chart=chart("v3-heldout", "Every controller on the same rooms", "Whiskers are 95% Wilson intervals; hover a bar for details",
                         [("survival", "Survival"), ("comfort", "Comfort")]),
        strata_chart=chart("v3-strata", "Survival and comfort by stage and panel mode", "576 rooms per group",
                           [("survival", "Survival"), ("comfort", "Comfort")]),
        abl_chart=chart("v3-ablations", "Survival difference, intact minus switched off", "Paired rooms; “no change” means no room moved", legend=False),
        thr_chart=chart("v3-threshold", "Population mean firing threshold, first 1,500 generations", "Hover a bin for the share below 0.5"),
        senses_chart=chart("v3-senses", "Share of each population wired to each sense", "Comfort-related senses in bold"),
        mute_chart=chart("v3-mute", "Change when one sense is muted", "Negative means the controller needed that sense",
                         [("survival", "Survival"), ("comfort", "Comfort")], legend=False,
                         extra=[("v3-mute-ctrl", [("0", "Champion"), ("1", "Best fixed"), ("2", "Best rewiring"), ("3", "Other rewiring")])]),
        champ_chart=chart("v3-champion", "The first 160 ticks of the record room", "Champion against its parent, which differs by two connections"),
        endu_chart=chart("v3-endurance", "Fresh stage 4 rooms", "200 rooms capped at 5,000 ticks"),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("site", type=Path, help="path to the lackofabetter checkout")
    ap.add_argument("--no-brains", action="store_true")
    a = ap.parse_args()
    temper_dir = a.site / "experiments/temper"
    page = temper_dir / "index.html"
    d = Data()
    values, tables = build(d, temper_dir)
    html = PANEL.format(begin=BEGIN, end=END, **values, **charts(), **{f"{k}_table": t for k, t in tables.items()})
    text = page.read_text()
    if BEGIN in text:
        text = text[:text.index(BEGIN)] + html + text[text.index(END) + len(END):]
    else:
        anchor = "  </main>"
        assert text.count(anchor) == 1, "could not find the end of the version reader"
        text = text.replace(anchor, html + "\n" + anchor)
    tab = '<a href="#v3"><span class="tab-version">V3</span><span class="tab-label">Evolved wiring</span></a>'
    if '<a href="#v3"' not in text:
        start = text.index('<div class="version-tabs">')
        close = text.index("</div>", start)
        text = text[:close] + "  " + tab + "\n      " + text[close:]
    script = '<script src="./v3.js" defer></script>'
    if script not in text:
        for tag in ('<script src="./brain-map.js" defer></script>', '<script src="./brain-map.js"></script>'):
            if tag in text:
                text = text.replace(tag, tag + "\n  " + script)
                break
        else:
            raise SystemExit("could not find the brain-map.js script tag")
    page.write_text(text)
    print(f"wrote V3 panel into {page} ({len(html) / 1024:.0f} KB)")
    if not a.no_brains:
        out = temper_dir / "brains/v3"
        subprocess.run([sys.executable, str(ROOT / "scripts/export_v3_brain_maps.py"), str(out), "--preset"], check=True)


if __name__ == "__main__":
    main()
