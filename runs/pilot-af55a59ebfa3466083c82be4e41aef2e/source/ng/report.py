"""Render an immutable run's measured results as Markdown, HTML, PDF and CSV."""
from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import shutil
import sqlite3
import statistics

import markdown
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, LongTable, Paragraph, SimpleDocTemplate, Spacer, TableStyle

from .model import DEFAULT_GENOME, PHYSICS


BASE = ["random", "oracle", "tabular", "ann", "stdp", "rstdp", "lookup", "fast", "fast_slow", "evolved"]
ABLATIONS = ["no_fast", "no_slow", "no_reward", "no_recurrence", "no_structural", "no_inhibition",
             "no_eligibility", "no_replay", "no_evolution"]
NAMES = dict(random="Random", oracle="Mapping oracle", tabular="Tabular RL", ann="Gradient ANN",
             stdp="SNN · STDP", rstdp="SNN · reward-STDP", lookup="Explicit lookup", fast="SNN + fast",
             fast_slow="SNN + fast + slow", evolved="Evolved hybrid", no_fast="Fast memory off",
             no_slow="Slow memory off", no_reward="Reward modulation off", no_recurrence="Recurrence off",
             no_structural="Rewiring off", no_inhibition="Inhibition off", no_eligibility="Eligibility off",
             no_replay="Replay off", no_evolution="Evolution off")
COLORS = dict(evolved="#086e71", lookup="#ad4c22", oracle="#677042", random="#726d77",
              no_eligibility="#ba6e1b", fast="#2f6598", fast_slow="#665497")
PLOT_RC = {"font.family":"DejaVu Sans","font.size":9.5,"axes.spines.top":False,
           "axes.spines.right":False,"axes.edgecolor":"#6a7777","axes.labelcolor":"#243838",
           "text.color":"#203231","xtick.color":"#455757","ytick.color":"#455757",
           "axes.titleweight":"semibold","axes.titlelocation":"left","figure.facecolor":"white"}
NAME = lambda k: NAMES.get(k, k.replace("_"," "))


def _table(db, name):
    return [dict(r) for r in db.execute(f"SELECT * FROM {name}")]


def _numeric(v):
    return isinstance(v, (int, float, bool, np.number)) and math.isfinite(v)


def _mean(episodes, key):
    vals = [r["metrics"].get(key) for r in episodes]
    vals = [v for v in vals if _numeric(v)]
    return float(np.mean(vals)) if vals else None


def _interval(values, groups, seed=116):
    """Percentile interval, resampling whole independent seed groups equally."""
    by = defaultdict(list)
    for value, group in zip(values, groups, strict=True):
        if _numeric(value):
            by[group].append(float(value))
    if len(by) < 2:
        return None, None
    values = np.array([np.mean(v) for v in by.values()])
    indices = np.random.default_rng(seed).integers(len(values), size=(4000,len(values)))
    return tuple(np.quantile(values[indices].mean(axis=1), [.025,.975]).tolist())


def _paired(left, right, metric="success"):
    partner = {(r["group_id"], r["seed"]):r for r in right}
    vals, groups = [], []
    for r in left:
        k = (r["group_id"], r["seed"])
        if k in partner:
            a, b = r["metrics"].get(metric), partner[k]["metrics"].get(metric)
            if _numeric(a) and _numeric(b):
                vals.append(a-b)
                groups.append(k[0])
    return (float(np.mean(vals)), *_interval(vals, groups), len(vals)) if vals else (None,None,None,0)


def _wilson(successes, n):
    if n == 0: return None,None
    p, z = successes/n, 1.95996398454
    mid = (p + z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0.,mid-half), min(1.,mid+half)


def num(x, n=1):
    return "—" if not _numeric(x) else f"{x:,.{n}f}"


def pct(x):
    return "—" if not _numeric(x) else f"{100*x:.1f}%"


def points(x):
    return "—" if not _numeric(x) else f"{100*x:+.1f}"


def ci(lo,hi,pctpoints=False):
    if lo is None or hi is None: return "—"
    formatter = points if pctpoints else pct
    return f"{formatter(lo)} to {formatter(hi)}"


def dump_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def experiment_summary(episodes):
    groups=defaultdict(list)
    for r in episodes:
        groups[(r["phase"],r["experiment"],r["model"],r["level"])].append(r)
    out=[]
    for (phase,ex,model,level), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        metric = "success" if ex == "B" else "accuracy"
        keys = sorted({k for r in rs for k,v in r["metrics"].items() if _numeric(v)})
        row=dict(phase=phase,experiment=ex,model=model,level=level,episodes=len(rs),
                 seed_groups=len(set(r["group_id"] for r in rs)),metric=metric)
        row["cluster_ci_low"],row["cluster_ci_high"]=_interval(
            [r["metrics"].get(metric) for r in rs],[r["group_id"] for r in rs])
        row.update({f"mean_{k}":_mean(rs,k) for k in keys})
        row["total_episode_seconds"]=sum(r["seconds"] for r in rs)
        row["failures"]=json.dumps(dict(Counter(r["metrics"].get("failure","") for r in rs
                                                if r["metrics"].get("failure"))),sort_keys=True)
        out.append(row)
    return out


class Report:
    def __init__(self, dest, run_id):
        self.dest=dest
        self.run_id=run_id
        self.parts=[]

    def title(self, text): self.parts.append(("title",text))
    def h(self, text): self.parts.append(("h",text))
    def p(self, text): self.parts.append(("p",text))
    def code(self, text): self.parts.append(("code",text))
    def table(self,cols,rows): self.parts.append(("table",(cols, list(rows))))
    def figure(self,filename,description): self.parts.append(("fig",(filename,description)))
    def link(self, title, url): self.parts.append(("link",(title,url)))

    def render(self):
        md=[]
        for kind, content in self.parts:
            if kind in ("title","h"):
                md.append(("# " if kind=="title" else "## ")+content)
            elif kind=="p": md.append(content)
            elif kind=="code": md.append("```bash\n"+content+"\n```")
            elif kind=="link": md.append(f"[{content[0]}]({content[1]})")
            elif kind=="fig": md.append(f"![{content[1]}](figures/{content[0]})")
            else:
                cols,rows=content
                lines=[cols, ["---"]*len(cols), *rows]
                md.append("\n".join("| "+" | ".join(str(x).replace("|","\\|") for x in row)+" |" for row in lines))
        source="\n\n".join(md)+"\n"
        (self.dest/"final_report.md").write_text(source)
        body=markdown.markdown(source,extensions=["tables","fenced_code"])
        for path in (self.dest/"figures").glob("*.png"):
            encoded=base64.b64encode(path.read_bytes()).decode()
            body=body.replace(f'src="figures/{path.name}"',f'src="data:image/png;base64,{encoded}"')
        css="""body{margin:0 auto;max-width:960px;padding:44px min(5vw,64px) 100px;color:#162f32;background:#fff;font:17px/1.65 system-ui,sans-serif}h1,h2{line-height:1.17;letter-spacing:-.035em}h1{font-size:clamp(2.55rem,6vw,4.8rem);margin:.3em 0;color:#0c4446}h2{font-size:1.7rem;border-top:1px solid #c4d6d2;padding-top:.9em;margin-top:1.7em}table{font-size:.84rem;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;display:block;overflow:auto}td,th{text-align:left;padding:.46em .7em;border-bottom:1px solid #dce5e4}th{background:#eaf2ef}p{max-width:83ch}a{color:#076866}pre{background:#eef4f2;padding:1em;overflow:auto}img{width:100%;height:auto}"""
        (self.dest/"final_report.html").write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroGenesis | Experimental report</title><style>'+css+'</style></head><body><main>'+body+'</main></body></html>')
        self._pdf()

    def _pdf(self):
        # Matplotlib distributes these fonts, allowing offline PDF rendering.
        fontdir=Path(matplotlib.get_data_path())/"fonts/ttf"
        for name,file in [("NG","DejaVuSans.ttf"),("NGB","DejaVuSans-Bold.ttf"),("NGMono","DejaVuSansMono.ttf")]:
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name,str(fontdir/file)))
        doc=SimpleDocTemplate(str(self.dest/"final_report.pdf"), pagesize=A4,leftMargin=42,rightMargin=42,
                topMargin=42,bottomMargin=43, title="NeuroGenesis | Experimental report")
        def style(name,font,size,leading,**kw):
            return ParagraphStyle(name=name,fontName=font,fontSize=size,leading=leading,
                                  textColor=colors.HexColor("#203638"),alignment=TA_LEFT,**kw)
        styles={"title":style("NGtitle","NGB",31,37,spaceAfter=11,keepWithNext=True),
                "h":style("NGh","NGB",15,20,spaceBefore=13,spaceAfter=6,keepWithNext=True),
                "p":style("NGp","NG",9,14,spaceAfter=7),
                "code":style("NGcode","NGMono",7.4,11,spaceAfter=4),
                "cell":style("NGcell","NG",7.1,10),
                "header":style("NGheader","NGB",7.1,10)}
        story=[]
        for kind,v in self.parts:
            if kind in ("title","h","p","code"):
                story.append(Paragraph(html.escape(v).replace("\n","<br/>"),styles[kind]))
            elif kind=="link":
                story.append(Paragraph(f'<a href="{html.escape(v[1])}" color="#086e71">{html.escape(v[0])}</a>',styles["p"]))
            elif kind=="fig":
                path=self.dest/"figures"/v[0]
                w,h=ImageReader(str(path)).getSize()
                story.append(Image(str(path),width=doc.width-10,height=(doc.width-10)*h/w))
                story.append(Spacer(1,5))
            else:
                cols,rows=v
                if not rows: continue
                data=[[Paragraph(html.escape(str(c)),styles["header"]) for c in cols]]
                data.extend([[Paragraph(html.escape(str(c)),styles["cell"]) for c in row] for row in rows])
                rel=np.array([max(6.,min(27.,max(len(str(r[i])) for r in [cols,*rows])*.75)) for i in range(len(cols))])
                widths=(doc.width-12)*rel/rel.sum()
                table=LongTable(data,colWidths=widths.tolist(),repeatRows=1,hAlign="LEFT")
                table.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),
                    ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#deece7")),
                    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f5f8f7")]),
                    ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
                    ("LEFTPADDING",(0,0),(-1,-1),4),("RIGHTPADDING",(0,0),(-1,-1),4)]))
                story.extend([table,Spacer(1,7)])
        def page(canvas,d):
            canvas.setFont("NG",8)
            canvas.setFillColor(colors.HexColor("#637674"))
            canvas.drawString(42,22,"NeuroGenesis  /  "+self.run_id)
            canvas.drawRightString(A4[0]-42,22,str(d.page))
        doc.build(story,onFirstPage=page,onLaterPages=page)
