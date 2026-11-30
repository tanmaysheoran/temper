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


def _finish(fig, path):
    fig.tight_layout(pad=1.15)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_figures(run, dest, episodes, generations):
    plt.rcParams.update(PLOT_RC)
    figs=dest/"figures"
    figs.mkdir(exist_ok=True)
    returned={}
    by=defaultdict(list)
    for r in episodes:
        if r["phase"] in ("test","control"):
            by[(r["experiment"],r["model"])].append(r)
    fig,axes=plt.subplots(1,2,figsize=(9.25,3.6),gridspec_kw={"width_ratios":[1.5,1]})
    ax=axes[0]
    ax.axhspan(23,25,color="#b2d5bf",alpha=.55)
    for model in ("random","oracle","lookup","evolved"):
        paths=[]
        for r in by["B",model]:
            with np.load(run/r["artifact"],allow_pickle=False) as d:
                paths.append(np.r_[44.,d["temperature"]])
        if not paths: continue
        arr=np.array(paths)
        q=np.quantile(arr,[.1,.5,.9],axis=0)
        clr=COLORS[model]
        if model=="evolved":
            ax.fill_between(range(len(q[0])),q[0],q[2],color=clr,alpha=.14)
        ax.plot(q[1],color=clr,label=NAME(model),lw=1.8)
    ax.set(xlabel="Room interaction",ylabel="Temperature (°C)",title="Trajectory across rooms")
    ax.legend(fontsize=7.4,frameon=False,ncol=2)
    ax=axes[1]
    b=by["B","evolved"]
    frac=[r["metrics"]["maintenance"] for r in b]
    if frac:
        ax.hist(frac,bins=np.linspace(0,1,11),color=COLORS["evolved"],edgecolor="white")
    ax.axvline(.9,color=COLORS["lookup"],ls="--")
    ax.set(xlabel="Fraction in band",ylabel="Episodes",title="Post-entry maintenance")
    _finish(fig,figs/"temperature.png")
    returned["temperature"]="Temperature trajectories across held-out rooms and distribution of post-entry maintenance."
    fig,axes=plt.subplots(1,3,figsize=(9.3,3.2))
    for ax,ex,title,xlabel in zip(axes,"ADF",["New association","Interference","Temporal credit"],
                                 ["Demonstrations","Other experiences","Action delay (ticks)"]):
        for model in ("lookup","no_eligibility","evolved"):
            series=defaultdict(list)
            for r in by[ex,model]: series[r["level"]].append(r)
            xx,yy,lower,upper=[],[],[],[]
            for dose,rs in sorted(series.items()):
                yy.append(_mean(rs,"accuracy"));xx.append(dose)
                lo,hi=_wilson(sum(r["metrics"]["correct"] for r in rs),sum(r["metrics"]["trials"] for r in rs))
                lower.append(lo);upper.append(hi)
            if xx:
                ax.plot(xx,yy,"o-",color=COLORS[model],ms=3.8,label=NAME(model),lw=1.5)
                if model=="evolved": ax.fill_between(xx,lower,upper,color=COLORS[model],alpha=.14)
        if ex=="D": ax.set_xscale("log")
        ax.axhline(.25,color="#869390",ls=":",lw=1)
        ax.set(title=title,xlabel=xlabel,ylim=(-.03,1.06))
        ax.set_yticks([0,.25,.5,.75,1],labels=["0","¼","½","¾","1"])
    axes[0].set_ylabel("Correct effect predictions")
    axes[-1].legend(loc="lower left",frameon=False,fontsize=7)
    _finish(fig,figs/"memory.png")
    returned["memory"]="Dose response, retention and delayed credit with descriptive Wilson intervals for the evolved agent."
    if generations:
        fig,axes=plt.subplots(1,2,figsize=(9.3,3.15))
        xs=[g["gen"] for g in generations]
        axes[0].fill_between(xs,[g["worst"] for g in generations],[g["best"] for g in generations],alpha=.14,color="#086e71")
        axes[0].plot(xs,[g["mean"] for g in generations],"o-",label="Population mean",color="#086e71")
        axes[0].plot(xs,[g["best"] for g in generations],".-",label="Generation best",color="#163f41")
        axes[0].plot(xs,[g["validation"] for g in generations],"s--",label="Validation",color="#ac5528")
        axes[0].set(title="Fitness by generation",xlabel="Generation",ylabel="Normalized fitness")
        axes[0].legend(fontsize=7,frameon=False)
        axes[1].plot(xs,[g["diversity"] for g in generations],"o-",color="#516f48")
        axes[1].set(title="Genomic diversity",xlabel="Generation",ylabel="Recorded diversity")
        _finish(fig,figs/"evolution.png");returned["evolution"]="Generation fitness range and recorded population diversity."
    if b:
        fig,axes=plt.subplots(1,2,figsize=(9.3,3.15))
        abs_changes=[]; spike=[]; ops=[]; initial=[]; final=[]
        for r in b:
            path=run/r["artifact"]
            with np.load(path,allow_pickle=False) as ar:
                abs_changes.append(ar["weight_change"]);spike.append(ar["spikes"]);ops.append(ar["ops"])
            for ending,acc in (("initial",initial),("final",final)):
                path2=path.with_name(path.stem+"."+ending+".npz")
                if path2.exists():
                    with np.load(path2,allow_pickle=False) as ar:
                        if "c_weight" in ar: acc.append(ar["c_weight"])
        ax=axes[0]
        for arr,c,label in [(initial,"#8b9a94","Initial"),(final,"#086e71","Final")]:
            if arr:
                ax.hist(np.concatenate(arr),bins=55,density=True,histtype="step",lw=1.7,color=c,label=label)
        ax.set(title="LIF synapse weights",xlabel="Signed weight",ylabel="Density")
        if initial or final: ax.legend(frameon=False,fontsize=8)
        ax=axes[1]
        xx=np.arange(1,len(abs_changes[0])+1)
        mat=np.array(abs_changes)
        q=np.quantile(mat,[.1,.5,.9],axis=0)
        ax.fill_between(xx,q[0],q[2],color="#086e71",alpha=.16)
        ax.plot(xx,q[1],color="#086e71")
        ax.set(title="Recorded weight change",xlabel="Room interaction",ylabel="Absolute update magnitude")
        _finish(fig,figs/"weights.png")
        returned["weights"]="Pooled initial and final signed LIF weights and absolute update magnitude through the trial."
    return returned


def _texts(report, cfg, gene, gens, episodes):
    report.h("Hypothesis and success criteria")
    report.p("A sparse cue-driven synaptic memory may bind an action to its observable consequences in a single exposure. The harder hypothesis is that a locally plastic spiking controller can use these associations in closed loop while room dynamics, internal state and the signs of toggle effects change.")
    report.p(f"The preferred temperature is 24 °C. Success requires reaching 23–25 °C from 44 °C within {cfg['reach_budget']} interactions and remaining inside it for at least {pct(cfg['maintenance_threshold'])} of the subsequent {cfg['window']} interactions. The population-level targets are {pct(cfg['success_threshold'])} successful episodes and {pct(cfg['recall_threshold'])} one- or two-shot recall. Retention after interference is also required. All thresholds come from the archived configuration.")
    report.h("Room dynamics and information boundary")
    report.p("For thermal velocity v, inertia ρ, leak ℓ and device powers C and H, the simulator uses v′ = ρv + (1 − ρ)[ℓ(Tambient − T) − C·AC + H·heater], followed by T′ = T + v′. Button identities are permuted. Nonzero actions toggle devices, and action zero waits. The optional master switch blocks other presses when off. Device loads accumulate simulated energy units per tick. The agent observes temperature, light, sound and power. Only the oracle and evaluator receive mappings.")
    report.p("The intrinsic preference is D = (T − 24)². Reward is the decrease in sensed discomfort, less optional action and energy costs. In the autonomous benchmark, ambient temperature, leakage, thermal inertia and device rates vary across rooms. Controlled probes set ambient equal to the initial temperature to isolate a button’s sensory effect. Their reset manipulations remove pre-existing velocity and device state.")
    report.h("Architecture and learning rules")
    report.p(f"The selected architecture has {gene.get('sensory')} sensory, {gene.get('recurrent')} recurrent, {gene.get('value')} value and {gene.get('motor')} motor spiking cells and {gene.get('memory_capacity')} associative units. One circuit tick follows each observed interaction. Thermal receptive fields, sensory channels, an action copy and interoceptive currents drive the LIF populations.")
    report.p("Within a tick, an available neuron integrates V′ = Vrest + β(V − Vrest) + Iext + Σ wᵢsᵢ(t − dᵢ). Threshold crossing emits a spike, resets the membrane and starts a refractory interval. Synaptic signs follow the presynaptic cell. The sparse edge list stores initial and current weight, delay, rate, bounds, age and activity. The implementation scans vectors of edges to propagate delayed arrivals.")
    report.p("Hebbian updates multiply the arrival and postsynaptic spike. Pair STDP uses L = xpre·spost − 1.05·xpost·sarrive, where x are exponentially decaying traces of earlier events. Reward-STDP integrates e′ = λe + L and scales the weight change by η·e′·g·tanh(R/20). The three-factor variant also divides by 1 + 4·post firing rate and adds incoming weight scaling towards a target rate of 0.12. A separate homeostatic condition uses rate scaling and decay. Weight decay pulls each synapse toward its initial value, and eligible weak inactive edges may acquire new targets. The same timing rule on excitatory and inhibitory magnitudes simplifies biological diversity.")
    report.p("Each action and observed power state selects a fixed random sparse assembly. Temperature, light, sound and a temporal-context input modulate gains. A normalized cue k predicts outcomes through kᵀW. A write uses Wᵢⱼ ← Wᵢⱼ + ηkᵢ(yⱼ − ŷⱼ) on active rows. Its six output coordinates encode four sensory changes, intrinsic value and familiarity. Fast binding uses unit gain by default. Fast and slow matrices decay at different rates. Slow writes depend on outcome salience, and replay samples occupied fast rows for transfer. Shared assemblies permit interference. This floating-point, error-correcting synaptic memory is separate from the spiking circuit.")
    report.p("The five-way action evaluator combines thermal forecasts, urgency-dependent exploration, estimated familiarity, learned tabular action values and filtered motor spikes. Its hand-designed priors include a 2.4-tick forecast, a penalty for pressing, an estimate of current slope, and the assumption that toggling a button twice reverses its effect. A short-lived record of the latest press assigns subsequent changes of slope to that action. Longer delays lose credit when the trace expires or another press replaces it. This is an external controller with learned numerical inputs. A successful choice alone does not demonstrate a recurrent circuit learned a causal model.")
    report.h("Experimental design")
    report.table(["Assay","Training and readout","Outcome"],[
        ["A · binding","0, 1, 2, 5 or 10 forced demonstrations of a randomly selected button. Each starts in a fresh 24 °C room with the same mapping.","Frozen four-way sensory effect prediction."],
        ["B · regulation","A fresh agent explores a hot room online. It receives consequences after choosing each action.","First arrival and occupancy during the subsequent window."],
        ["C · goal transfer","Teach each button once at 24 °C. Reset at 44 °C with memory intact.","First chosen button activates cooling."],
        ["D · retention","Teach one button once, then press other buttons in 10, 100 or 1,000 freshly reset rooms starting between 18 and 44 °C.","Four-way recall of the original effect."],
        ["E · remapping","Teach all four, swap two identities, then alternate corrective demonstrations of the swapped pair.","Two changed predictions, first evidenced recovery, and recall of the two unchanged buttons."],
        ["F · delay","Press the cooling control once at 44 °C, then wait for the programmed delay to elapse.","Recall of the cooling effect, also scored without tie credit."],
        ["G · composition","Observe power on with power initially off, and cooling with power initially on, in separate rooms. Reset hot with power off.","Both held-out actions in the necessary order, and resulting cooling."],
        ["H · instruction","A structured symbol pairs a button with a unit cooling-direction vector. The agent takes no training action.","First choice in a hot room and direct memory readout."]])
    report.p("In A, D, E and F, the classifier chooses the strongest of −ΔT, +ΔT, +Δlight and +Δsound. A seeded ordering breaks ties. Four-way chance is 25% under uniformly random guessing. Evidenced recall requires a unique positive prediction with nonzero familiarity. A tie that happens to score correctly is counted only in forced-choice accuracy. C, G and H use actual actions with the acting policy’s exploration enabled. Held-out probe actions receive no subsequent learning feedback. In G the second decision sees the new sensory state, with no intervening circuit or controller update. H uses a predefined numerical meaning for the instruction symbol.")
    report.h("Population search and selection")
    report.p(f"The configured population is {cfg['population']} with a ceiling of {cfg['generations']} generations and an evaluation budget of {cfg.get('individual_budget','unspecified')} individuals. Search varies module sizes, delays of learning traces, connectivity, excitatory fraction, threshold, decay rates, learning and reward gains, memory capacity, consolidation, inhibition-related parameters, exploration and structural plasticity. Every ordinary offspring constructs fresh weights and begins with empty lifetime associations. Search and selection-validation use separate permutation pools.")
    report.table(["Fitness component","Weight"],[(k.replace("_"," "),pct(v)) for k,v in cfg["fitness_weights"].items()])
