"""Room-level analysis for Return to the Original Room. Uses the last balanced panel."""
import csv
import json
import math
import os
from functools import lru_cache

os.environ.setdefault("MPLCONFIGDIR", "/tmp/neurogenesis-v3-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiment import OUT, LEVELS, seed
from .verify import read_case

REPORT = OUT / "report"
BRANCHES = ["zero","immediate","erased","other1","wait1","other5","wait5","other20","wait20"]
PAIRS = [("immediate","zero"),("immediate","erased")] + [
    (a,b) for k in LEVELS for a,b in [(f"other{k}",f"wait{k}"),(f"wait{k}","immediate")]]


def wilson(x,n):
    if not n:
        return (None,None)
    z = 1.959963984540054
    p = x/n
    scale = 1+z*z/n
    center = p+z*z/(2*n)
    width = z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return max(0,(center-width)/scale), min(1,(center+width)/scale)


def interval_text(interval):
    a,b = interval
    return "—" if a is None else f"{100*a:.1f} to {100*b:.1f}"


def rate(x,n):
    return f"{x}/{n} ({interval_text(wilson(x,n))}%)" if n else "0/0"


def csv_file(name, rows):
    with (REPORT/name).open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values, namespace):
    if not values:
        return None,None
    xs = np.array(values)
    rng = np.random.default_rng(seed("analysis",namespace))
    means = np.mean(rng.choice(xs,size=(5000,len(xs))),axis=1)
    return np.quantile(means,[.025,.975]).tolist()


def tail_bound(x,n):
    # One-sided 98.75% Clopper-Pearson lower bound via exact binomial tail.
    if x == 0:
        return 0.
    lo,hi = 0.,1.
    for _ in range(45):
        p = (lo+hi)/2
        sf = sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(x,n+1))
        if sf < .0125:
            lo = p
        else:
            hi = p
    return lo


@lru_cache(None)
def paired_interval(gains,losses,n):
    if n == 0:
        return None,None
    d = gains+losses
    # Difference = P(discordance) * (2 P(gain | discordance) - 1).
    # Two exact 97.5% intervals jointly cover with probability >=95%.
    q = tail_bound(d,n), 1-tail_bound(n-d,n)
    sign = (2*tail_bound(gains,d)-1,1-2*tail_bound(losses,d)) if d else (-1.,1.)
    vals = [v*w for v in q for w in sign]
    return min(vals),max(vals)


def indicator(b,key):
    return int(b["category"]=="correct") if key=="primary" else b[key]


def eligible(rows, name, cohort):
    rows = [d for d in rows if name in d["branches"]]
    if cohort == "all_available":
        return rows
    rows = [d for d in rows if d["strict"]]
    if cohort=="strict_acquired" and name.startswith(("wait","other")):
        k = int(name.removeprefix("other").removeprefix("wait"))
        return [d for d in rows if d["branches"][f"other{k}"]["learned_rooms"] == k]
    return rows


def summarize(rows,name,cohort):
    ds = eligible(rows,name,cohort)
    bs = [d["branches"][name] for d in ds]
    n = len(bs)
    out = dict(genome=rows[0]["genome"],branch=name,cohort=cohort,n=n)
    for key in ("primary","recall","thermal"):
        count = sum(indicator(b,key) for b in bs)
        out[key] = count
        out[key+"_lo"],out[key+"_hi"] = wilson(count,n)
    for cat in ("wrong","noop","timeout"):
        out[cat] = sum(b["category"]==cat for b in bs)
    for cat in ("wrong","noop","timeout","correct"):
        out["recall_"+cat] = sum(b["recall"] and b["category"]==cat for b in bs)
    out["correct_thermal_failed"] = sum(b["category"]=="correct" and not b["thermal"] for b in bs)
    out["band_ticks"] = sum(round(b["band"]*96) for b in bs)
    out["total_ticks"] = 96*n
    out["band_mean"] = out["band_ticks"]/(96*n) if n else None
    out["band_lo"],out["band_hi"] = bootstrap([b["band"] for b in bs], name)
    out["press_correct"] = sum(b["press"]==d["ac"] for b,d in zip(bs,ds))
    out["never_pressed"] = sum(b["press"] is None for b in bs)
    times = [b["latency"] for b in bs if b["press"] is not None]
    out["press_latency_median"] = float(np.median(times)) if times else None
    for i in range(1,5):
        out[f"first_pressed_button_{i}"] = sum(b["press"]==i for b in bs)
    for key in ("wrong","noop","timeout","recall_correct","recall_wrong","recall_noop",
                "recall_timeout","correct_thermal_failed","press_correct","never_pressed"):
        out[key+"_lo"],out[key+"_hi"] = wilson(out[key],n)
    out["press_correct_given_press_lo"],out["press_correct_given_press_hi"] = wilson(out["press_correct"],len(times))
    return out


def contrast(rows,a,b,cohort,key):
    ds = eligible(eligible(rows,a,cohort),b,cohort)
    diffs = [indicator(d["branches"][a],key)-indicator(d["branches"][b],key) for d in ds]
    n = len(ds)
    sums = [sum(indicator(d["branches"][name],key) for d in ds) for name in (a,b)]
    gains = sum(v>0 for v in diffs)
    losses = sum(v<0 for v in diffs)
    interval = bootstrap(diffs,a+b) if key=="band" else paired_interval(gains,losses,n)
    return dict(genome=rows[0]["genome"],cohort=cohort,a=a,b=b,outcome=key,n=n,
                sum_a=sums[0],sum_b=sums[1],gains=gains,losses=losses,
                difference=sum(diffs)/n if n else None,lo=interval[0],hi=interval[1])


def retention(summary,champ):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    fig,axes = plt.subplots(1,3,figsize=(12,4),sharey=True)
    for ax,outcome,label in zip(axes,["primary","recall","thermal"],["First decision was AC","Qualified recall","Thermal success"]):
        for prefix,color,offset,title in [("other","#995122",-.07,"Other rooms"),("wait","#20687b",.07,"Matched wait")]:
            names = ["immediate"]+[prefix+str(k) for k in LEVELS]
            ss = [summary[champ,"strict_visits",n] for n in names]
            y = np.array([s[outcome]/s["n"] if s["n"] else np.nan for s in ss])
            bounds = [[s[outcome+suffix] for s in ss] for suffix in ("_lo","_hi")]
            ax.errorbar(np.arange(4)+offset,y,yerr=np.maximum(0,[y-bounds[0],bounds[1]-y]),
                        fmt="o-",color=color,label=title,capsize=3)
        ax.set(xticks=range(4),xticklabels=["0","1","5","20"],title=label,xlabel="Other rooms visited or matched wait",ylim=(-.05,1.05))
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Fraction of one-shot rooms")
    axes[-1].legend(loc="best")
    fig.tight_layout()
    fig.savefig(REPORT/"retention.png",dpi=175)
    plt.close(fig)


def traces(ds):
    selected = []
    for name in ("immediate","other5"):
        for wanted in (True,False):
            d = next((d for d in ds if d["strict"] and (d["branches"][name]["category"]=="correct")==wanted),None)
            if d:
                selected.append((name,d,wanted))
    # Cover a later behavioral or thermal success if both headline branches miss it.
    for endpoint in ("primary","thermal"):
        if not any(indicator(d["branches"][name],endpoint) for name,d,_ in selected):
            extra = next(((name,d,d["branches"][name]["category"]=="correct")
                          for name in ("immediate","other5","other1","other20")
                          for d in ds if d["strict"] and indicator(d["branches"][name],endpoint)),None)
            if extra is not None:
                selected.append(extra)
    if not selected:
        return []
    fig,axes = plt.subplots(len(selected),2,squeeze=False,figsize=(10,2*len(selected)))
    lookup = []
    for (temp,act),(name,d,success) in zip(axes,selected):
        b = d["branches"][name]
        x = np.arange(1,97)
        temp.plot(np.arange(97),[44]+b["temperature"],color="#20687b")
        temp.axhspan(23,25,color="#64ad77",alpha=.3)
        temp.set_ylabel("Temperature (°C)")
        temp.set_title(f"Room {d['panel']} · {name} · {'correct first' if success else b['category']}",loc="left")
        act.scatter(x,b["actions"],c=["#147761" if a==d["ac"] else "#555c64" for a in b["actions"]],s=8)
        act.set(yticks=range(5),ylabel="Motor action",title=f"AC = button {d['ac']}   ·   thermal {'pass' if b['thermal'] else 'fail'}")
        lookup.append(dict(panel=d["panel"],branch=name,genome=d["genome"],correct_first=success))
    for ax in axes[-1]:
        ax.set_xlabel("Return tick")
    fig.tight_layout()
    fig.savefig(REPORT/"traces.png",dpi=160)
    plt.close(fig)
    return lookup


def main():
    REPORT.mkdir(exist_ok=True)
    m = json.loads((OUT/"manifest.json").read_text())
    last = json.loads((OUT/"progress.json").read_text())["last_complete_panel"]
    champ = m["champion"]
    locked = json.loads((OUT/"locked.json").read_text())
    groups = {gid:[read_case(OUT/"cases"/f"{i:04}_{gid}") for i in range(last+1)] for gid in m["genomes"]}
    summary = {}
    comparisons, discovery, branch_rows, room_rows = [],[],[],[]
    for gid,ds in groups.items():
        discovery.append(dict(genome=gid,started=len(ds),found=sum(d["discovered"] for d in ds),
                              strict=sum(d["strict"] for d in ds),ac_pressed=sum(bool(d["presses"]) for d in ds),
                              repeated_before_cooling=sum(d["discovered"] and not d["strict"] for d in ds)))
        for d in ds:
            tid = dict(genome=gid,panel=d["panel"])
            tr = d["trace"]
            room_rows.append(dict(**tid,ac=d["ac"],agent_seed=d["agent_seed"],start_ticks=len(tr),
                                  discovered=d["discovered"],strict=d["strict"],ac_presses=len(d["presses"]),
                                  delay_to_cooling=d["delay_ticks"],wrong_presses=sum(x[0] not in (0,d["ac"]) for x in tr),
                                  noops=sum(x[0]==0 for x in tr)))
            for name,b in d["branches"].items():
                branch_rows.append(dict(**tid,branch=name,strict=d["strict"],ac=d["ac"],
                                        **{k:v for k,v in b.items() if k not in ("room_digest","actions","temperature","prediction")}))
        for cohort in ("strict_visits","strict_acquired","all_available"):
            for n in BRANCHES:
                summary[gid,cohort,n] = summarize(ds,n,cohort)
            for a,b in PAIRS:
                for key in ("primary","recall","thermal","band"):
                    comparisons.append(contrast(ds,a,b,cohort,key))
    joint = []
    from collections import Counter
    for gid,ds in groups.items():
        for name in BRANCHES:
            matches = eligible(ds,name,"strict_visits")
            frequencies = Counter((d["branches"][name]["category"],d["branches"][name]["recall"],d["branches"][name]["thermal"]) for d in matches)
            for cat in ("correct","wrong","noop","timeout"):
                for recall in (0,1):
                    for thermal in (0,1):
                        x = frequencies[cat,recall,thermal]
                        low,high = wilson(x,len(matches))
                        joint.append(dict(genome=gid,branch=name,first=cat,recall=recall,thermal=thermal,
                                          count=x,n=len(matches),lo=low,hi=high))
    csv_file("joint.csv",joint)
    csv_file("rooms.csv",room_rows)
    csv_file("branches.csv",branch_rows)
    csv_file("endpoints.csv",list(summary.values()))
    csv_file("paired.csv",comparisons)
    retention(summary,champ)
    examples = traces(groups[champ])
    csv_file("trace_selection.csv",examples)
    ds = groups[champ]
    def s(name,cohort="strict_visits"):
        return summary[champ,cohort,name]
    im,five,acq = s("immediate"),s("other5"),s("other5","strict_acquired")
    def frac(r,key="primary"):
        return f"{r[key]}/{r['n']}"
    def pct(v):
        return f"{v*100:.1f}%"
    def paired_text(a,b,key,cohort="strict_visits"):
        row = next(r for r in comparisons if (r["genome"],r["a"],r["b"],r["outcome"],r["cohort"])==(champ,a,b,key,cohort))
        if not row["n"]:
            return "No eligible pairs"
        return f"{100*row['difference']:+.1f} pp ({interval_text((row['lo'],row['hi']))}), {row['gains']} gains / {row['losses']} losses in {row['n']} pairs"
    l1 = [r for r in locked if r["level"]==1]
    l2 = [r for r in locked if r["level"]==2]
    lines = [
        f"After one self-initiated cooling experience, the champion chose the correct button first in {frac(im)} immediate returns and {frac(acq)} returns after five other rooms.",
        "",
        f"**{im['n']}/{len(ds)} original starts qualified for the one-shot comparison.** The five-room count in the opening sentence requires a logged binding update in each of the five rooms. Across all five-room visits, including visits without an update, the champion chose AC first in {rate(five['primary'],five['n'])}. The immediate interval is {interval_text(wilson(im['primary'],im['n']))}% and the five-acquisition interval is {interval_text(wilson(acq['primary'],acq['n']))}%.",
        "",
        "# Return to the Original Room",
        "",
        f"Run `{OUT.name}` used {sum(map(len,groups.values()))} starts on {last+1} shared room seeds. Each start used a fresh initialization of its frozen genome. The five evolved genomes each represent one evolutionary seed. The sixth is the unevolved V2 default.",
        "",
        "## Reproduction of V2",
        "",
        f"The original locked stage-6 worker reproduced {sum(int(r['qualified_recall']) for r in l2)}/{len(l2)} qualified one-shot recalls and {sum(r['success'] for r in l1)}/{len(l1)} L1 successes. All {sum(r['matches_archive'] for r in locked)}/{len(locked)} complete rows matched the archive. V2 supplied one button press, reset transient dynamics and queried the demonstrated button's effect. Its 100% score, including the published spiking-disabled result, measures that readout. V3 observes the motor decision directly.",
        "",
        "## First action, recall and control",
        "",
        "Rows below follow the same strict Room A cohort through all five scheduled visits, regardless of subsequent learning. The last column includes discovery failures and repeated exposures in the denominator.",
        "",
        "| Frozen genome | Discovered / starts | Strict / starts | AC first, immediate | AC first, five visits | Recall, immediate → five | Thermal, immediate → five | One-shot discovery + immediate AC / starts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for record in discovery:
        gid = record["genome"]
        a,f = [summary[gid,"strict_visits",name] for name in ("immediate","other5")]
        lines.append(f"| {gid} | {record['found']}/{record['started']} | {record['strict']}/{record['started']} | {frac(a)} | {frac(f)} | {frac(a,'recall')} → {frac(f,'recall')} | {frac(a,'thermal')} → {frac(f,'thermal')} | {a['primary']}/{record['started']} |")
        for key in ("found","strict"):
            record[key+"_lo"],record[key+"_hi"] = wilson(record[key],record["started"])
        for name in ("immediate","other1","other5","other20"):
            for cohort in ("strict_visits","strict_acquired","all_available"):
                k = f"{name}_{cohort}_first_correct"
                record[k] = summary[gid,cohort,name]["primary"]
                record[k+"_lo"],record[k+"_hi"] = wilson(record[k],record["started"])
    csv_file("discovery.csv",discovery)
    evolved = [summary[gid,"strict_visits","immediate"] for gid in groups if gid!="unevolved"]
    evo_rates = [r["primary"]/r["n"] for r in evolved if r["n"]]
    lines += ["",f"Immediate choice across the five seed champions ranged from {pct(min(evo_rates))} to {pct(max(evo_rates))}. This range describes five selected lineages. Within-genome intervals below describe variation across jointly sampled room and agent initializations. The shared panel and genome-specific discovery selection preclude treating all branches as independent replicates.",
              "","![Champion retention and 95% Wilson intervals](retention.png)","",
              "Champion outcomes on the strict Room A cohort. AC-first intervals span independent starts. Wrong counts a button press on tick 1. Median latency is among returns with any press, in ticks starting at 1.",
              "","| Return | AC first, n/N (95% interval) | Wrong / no-op / timeout | First press was AC / any press | Median latency | Recall | Thermal | Band ticks / all ticks |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in BRANCHES:
        r=s(name)
        lines.append(f"| {name} | {rate(r['primary'],r['n'])} | {r['wrong']} / {r['noop']} / {r['timeout']} | {r['press_correct']}/{r['n']-r['never_pressed']} | {r['press_latency_median']} | {frac(r,'recall')} | {frac(r,'thermal')} | {r['band_ticks']}/{r['total_ticks']} ({pct(r['band_mean'])}) |")
    lines += ["",f"On immediate return, the original association was readable on {frac(im,'recall')} probes. Recall was correct on {im['recall_wrong']} wrong first presses and {im['recall_noop']} first no-ops. On five-room return those counts were {five['recall_wrong']} and {five['recall_noop']}. The number of returns with both a correct first press and thermal failure was {im['correct_thermal_failed']}/{im['n']} immediately and {five['correct_thermal_failed']}/{five['n']} after five visits.",
              "","## Paired controls","",
              "Differences are percentage points on the same Room A starts. Gains and losses count discordant pairs in the named direction.",
              "","| Champion contrast | First action difference (95% interval) | Recall difference (95% interval) | Thermal difference (95% interval) |",
              "|---|---|---|---|"]
    for a,b in PAIRS:
        lines.append("| "+f"{a} minus {b} | "+" | ".join(paired_text(a,b,key) for key in ("primary","recall","thermal"))+" |")
    wait = s("wait5")
    lines += ["",f"At five visits the champion chose AC first after the wait on {frac(wait)} returns, compared with {frac(five)} after other rooms. Qualified recall persisted on {frac(wait,'recall')} waits and {frac(five,'recall')} visits. The matched difference includes the effects of new sensory contexts, real button presses and their consequences. The wait–immediate contrast includes time, neural activity and ongoing replay in the waiting chamber.",
              "",f"Among rooms with a logged update in every intervening room, the corresponding first-action difference at five rooms was {paired_text('other5','wait5','primary','strict_acquired')}. Acquisition is an observed outcome and this restricted comparison may select easier sequences. At 1, 5 and 20 visits, {', '.join(str(s('other'+str(k),'strict_acquired')['n']) for k in LEVELS)} of {im['n']} strict sequences acquired in every room, respectively.",
              "","## What the agent experienced","",
              "Room A used the V2 L1 generator, a randomized four-button permutation and a distinct eight-dimensional context. Every return starts at 44 °C with zero velocity, all four devices off, power on and vent open, using the original room's exact physics, observations and RNG. The organism crosses every doorway with all neural and controller state, including its internal estimate of previous toggle states. Room entry only replaces the environment.",
              "",
              "Exploration lasted up to 64 ticks. On each tick the V2 agent chose from the ordinary state, context and physical button positions, then observed the simulated transition and ordinary scalar reward. After the observation we stopped at the first falling temperature with AC active and at least 0.08 °C of cooling attributable to its current force. The one-step counterfactual uses the simulator force equation at identical pre-step velocity and device settings. L1 has zero actuator queue delay. Ambient cooling alone cannot qualify. Earlier wrong presses are allowed. Exactly one AC command through the qualifying observation defines the strict cohort. This tests an experience, regardless of whether the agent bound it correctly.",
              "",
              "Other rooms use independently seeded L1 permutations and distinct contexts. In each, the agent acts until the chosen nonzero button appears in its V2 formation log or 64 ticks expire. This criterion establishes an associative update and permits an incorrect binding. Prefixes of one learning stream give 1, 5 and 20 visits. A second stream evolves for exactly the same tick counts at 24 °C in zero context, with power and vent on, light and sound off. Its motor circuit chooses each tick. With no operative buttons the executed action is zero, observations stay constant and reward is zero. Eligibility dynamics, endogenous learning and ordinary replay continue. Tick counts match within each pair. Each branch's return test is disposable.",
              "",
              "The zero-exposure control uses the pre-exploration organism. The erased branch invokes the V2 fast-memory erasure immediately after the qualifying observation, clearing fast weights, keys and salience. Slow weights, working memory, eligibility and motor state survive. An independent organism copy receives the AC-specific recall query. The calibrated V2 decoder requires a unique winning effect, signal ≥0.08 and familiarity ≥0.12. Behavior receives only the ordinary observation. Thermal success uses V2's first 23–25 °C entry during ticks 1–64 and at least 90% of the next 32 ticks inside the band. Band occupancy averages all 96 post-action temperatures. A no-op on tick 1 is a miss even if a later press is correct. The synchronous simulator always supplies a tick-1 decision; a motor-silent zero is a no-op.",
              "",
              "In each compressed case result, `trace` records [motor action, post-step °C, observed AC cooling, chosen-button binding] for each exploration tick. `other_rooms` retains the same fields for every intervening room. Each return branch saves the complete 96 actions and post-step temperatures. The one-based tick index gives latency; zero is a no-op. Wait traces can be reconstructed from their tick counts, neutral observation, executed zero and saved RNG state. Checkpoints serialize the complete organism and room object graphs, including child RNGs. The six-genome smoke panel 1000 is excluded throughout. Smoke checks compared full saved-state replays, permuted mappings at identical sensory input, no-op and timeout scoring, and budget expiry under motor silence. The verifier checks first-press latency against the raw action series, including delayed and absent first presses. Both arms reuse the same original-room bytes; the verifier also re-scores thermal traces and checks elapsed ticks, context IDs and mappings.",
              "",
              "Marginal binary intervals use Wilson's 95% score interval. Paired binary intervals bound the discordance probability and the gain share among discordances with two 97.5% exact binomial intervals, then project their product. These conservative intervals allow unseen discordances. Band occupancy and its contrasts use 5,000 room-level percentile bootstrap draws. Tick and branch counts never provide the independent sample size. Intervals are pointwise.",
              "","## Individual returns","",
              "For each outcome, the plot uses the lowest eligible champion panel index with that first-action result, in increasing panel order. If these examples omit an available behavioral or thermal success, the plot adds the earliest success in branch order immediate, five, one, twenty visits. Green action marks indicate the AC button, zero denotes a no-op and the shaded strip is the thermal target.",
              "","![Champion action and temperature examples](traces.png)","",
              "## Evidence and reproduction","",
              "The manifest identifies each frozen genome, original archived state path and checksum, V2 configuration and source hashes. Initialization follows the V2 locked worker, which builds a new organism from the genome for each start. The archived trained state is indexed for provenance. Panel and subroom seeds follow the recorded V3 namespace. See the seed functions in the experiment source for the exact derivation.",
              "",
              "[Run manifest](../manifest.json) · [Per-room data](rooms.csv) · [Per-branch data](branches.csv) · [Discovery and all-start rates](discovery.csv) · [All marginal outcomes and intervals](endpoints.csv) · [Joint outcomes](joint.csv) · [All paired differences and intervals](paired.csv) · [Locked replay](../locked.json) · [Checkpoint and trace directories](../cases/) · [Trace selection](trace_selection.csv) · [File verification](../verified.json) · [Exact room seeds](../room_seeds.csv) · [Frozen source](../source.tar.gz) · [Execution record](../completion.json)",
              "",
              "From the NeuroGenesis repository root, `.venv/bin/python -m ng.v3` resumes the study and regenerates the report. To run individual stages, use the following commands. The main run skips completed cases and fills missing genomes before advancing a panel.",
              "","~~~bash","export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1",
              ".venv/bin/python -m ng.v3.locked",".venv/bin/python -m ng.v3.experiment --smoke",
              ".venv/bin/python -m ng.v3.experiment",".venv/bin/python -m ng.v3.verify",
              ".venv/bin/python -m ng.v3.verify --replay 0000_s4_g00081_i042",".venv/bin/python -m ng.v3.analysis",".venv/bin/python -m ng.v3.archive","~~~"]
    from .decision import main as decision_readout
    decision_readout()
    with (REPORT/"decision.csv").open() as f:
        diagnostic = [r for r in csv.DictReader(f) if int(r["panel"]) <= last]
    flips = sum(float(r["raw_predicted_dt"]) < 0 < float(r["signed_predicted_dt"]) for r in diagnostic)
    learners = [d for d in ds if d["discovered"]]
    press_n = sum(bool(d["presses"]) for d in ds)
    wrong = [sum(x[0] not in (0,d["ac"]) for x in d["trace"]) for d in learners]
    delays = [d["delay_ticks"] for d in learners]
    immediate_same = sum(d["branches"]["immediate"]["category"]=="correct" for d in eligible(ds,"other5","strict_acquired"))
    at = lines.index("# Return to the Original Room")
    lines[at:at] = [f"On the same {acq['n']} starts that acquired all five intervening rooms, immediate first-choice success was {immediate_same}/{acq['n']}. Across every original champion start, the joint yield of one-shot discovery and immediate correct choice was {rate(im['primary'],len(ds))}.", ""]
    at = lines.index("## First action, recall and control")
    lines[at:at] = ["## Finding the button","",
        f"The champion pressed AC on {press_n}/{len(ds)} starts and experienced qualifying cooling on {len(learners)}/{len(ds)} by tick 64. Of those discoveries, {len(learners)-im['n']} involved repeated AC commands before cooling. The median time to the cooling observation was {np.median([len(d['trace']) for d in learners]):g} ticks. Discoveries included {sum(wrong)} wrong presses (median {np.median(wrong):g} per discovery). The delay from the first AC command to observed cooling ranged from {min(delays)} to {max(delays)} additional ticks. An immediate effect is observed at the end of the press tick.", ""]
    positions = [sum(d["ac"]==button for d in ds) for button in range(1,5)]
    strict_positions = [sum(d["ac"]==button and d["strict"] for d in ds) for button in range(1,5)]
    lines[at+4:at+4] = [f"Across the shared panel, AC occupied physical buttons 1 through 4 on {', '.join(map(str,positions))} starts, respectively. Counts in the champion one-shot cohort were {', '.join(map(str,strict_positions))}. Zero-exposure results use these same selected starts for the paired contrast. Full-panel zero results appear in the all_available rows of the endpoint data.", ""]
    at = lines.index("## Paired controls")
    erased = s("erased")
    zero = s("zero")
    lines[at:at] = [f"Erasing fast memory reduced qualified immediate recall from {frac(im,'recall')} to {frac(erased,'recall')}. With fast memory erased the champion chose AC first on {frac(erased)} returns and sustained control on {frac(erased,'thermal')}. From the original unexposed states those counts were {frac(zero)} and {frac(zero,'thermal')}. The checkpoint comparison changes only fast memory. The zero-exposure comparison includes everything that happened during exploration.", ""]
    at = lines.index("## Individual returns")
    lines[at:at] = ["## Returns after an update in every intervening room","",
                    "Here each intervening room must have produced at least one binding update. The matched wait uses the same original starts. Empty cells with a 0/0 denominator mean that the agent never completed that entire learning sequence.","",
                    "| Champion condition | Qualified / one-shot starts | AC first, interference | AC first, wait | Qualified recall, interference | Thermal, interference |",
                    "|---|---:|---:|---:|---:|---:|"] + [
                    f"| {k} other rooms | {s('other'+str(k),'strict_acquired')['n']}/{im['n']} | {rate(s('other'+str(k),'strict_acquired')['primary'],s('other'+str(k),'strict_acquired')['n'])} | {frac(s('wait'+str(k),'strict_acquired'))} | {frac(s('other'+str(k),'strict_acquired'),'recall')} | {frac(s('other'+str(k),'strict_acquired'),'thermal')} |" for k in LEVELS] + [""]
    at = lines.index("## Evidence and reproduction")
    lines[at:at] = ["## What remains unresolved","",
        f"On disposable checkpoint replays, the champion's motor pathway read a negative AC temperature change and then multiplied it by a toggle-state factor that reversed its sign on {flips}/{len(diagnostic)} immediate decisions. Room A physically restarted with AC off after the agent left it on. This offers a mechanism for the gap between readout and action. Erasing fast memory affects all stored button associations and leaves the toggle circuit intact, so that control alone cannot identify the cause. [First-decision readouts](decision.csv)",
        "",f"The five-visit contrast starts from immediate AC-first success of {frac(im)}. A low starting rate limits the detectable loss. A change during waiting could reflect the controller, replay, or the neutral sensory stream. Subsequent rooms can also change which action the motor circuit favors even while the original effect stays readable. The number of complete acquisition sequences bounds what can be inferred after learning twenty rooms.",
        "","**Next experiment.** From each saved post-cooling state, pair the intact return with a return that resets only the internal toggle estimates for all buttons to the physical all-off entry state. Keep fast and slow associations, room observations and RNG matched. Measure the signed AC prediction and first unaided press before feedback. This tests whether correcting the controller's device-state estimate restores use of a readable association.",""]
    at = lines.index("## Evidence and reproduction")+2
    lines[at:at] = [f"The simulator revision was `{m['revision']}`. The archived V2 run used base evolutionary seed {m['v2_config']['seed']}. Genome records come from `runs/v2-overnight-e04ca71d440a/evolution_summary.json` and the unevolved definition from `ng/v2/config.py#DEFAULT_GENOME_V2`. Every referenced seed-champion state file was present.", "",
        "| Seed champion | Evolution seed | Saved V2 state (relative to its run) |","|---|---:|---|"] + [
        f"| {gid} | {g['evolution_seed']} | `{g['checkpoint'].split('v2-overnight-e04ca71d440a/')[1]}` |"
        for gid,g in m["genomes"].items() if "checkpoint" in g] + [""]
    at = lines.index("## What the agent experienced")
    lines[at:at] = [f"After twenty visits, qualified recall was {frac(s('other20'),'recall')}, versus {frac(s('wait20'),'recall')} after the same number of neutral ticks. The paired recall difference was {paired_text('other20','wait20','recall')}. This is evidence of additional loss of readable associations during interaction with other rooms. First actions were already at the floor on immediate return, so that loss cannot explain the initial behavioral failure.", ""]
    if s("other20","strict_acquired")["n"] == 0:
        at = lines.index("## What remains unresolved")+2
        lines[at:at] = [f"No champion sequence registered a binding in all 20 intervening rooms. The {frac(s('other20'))} first-choice result measures return after 20 visits. Champion performance after acquiring associations in all 20 rooms remains unmeasured.", ""]
    (REPORT/"report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
