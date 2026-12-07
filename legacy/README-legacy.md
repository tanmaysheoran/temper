# Temper Legacy Archive (v1 – v3.1)

This directory archives the superseded `v1`, `v2`, `v3`, and `v3.1` implementations on branch `v4/temper` so historical code, configs, genomes, and tests remain preserved in git history while `src/temper/` starts from a clean slate.

Historical run artifacts (`runs/`, Git LFS `.sqlite3`) and historical reports (`reports/`) remain untouched in their original locations at the repository root.

## Summary of Recorded Legacy Results & Retired Mechanisms

| Version | Archived Path(s) | Recorded Results | Why Retired in Temper v4 |
|---|---|---|---|
| **v1** | `legacy/ng/` (root modules) | 79.0% Exp B vs 85.0% Lookup; `no_fast` leaked 100% on Probe A(1) via uncalibrated `1e-8` argmax threshold | Relied on external Python action forecasting, explicit `self.parity`, and single-slot `self.pending` |
| **v2** | `legacy/ng/v2/`, `legacy/checkpoints_legacy/`, `legacy/docs_legacy/README-v2.md` | 1-shot=100%, L1 thermal=89.4% (`313/350`), **1,000-distractor retention=30.0%**, **5-room continual drop=-33.0 pp**, **multi-room gen=22.5%**, **inheriting lifetime weights=0.0%** | Hand-wired 8-population scaffold + decoupled fast/slow memory without bidirectional coupling (`O(sqrt(N))` wall) or active forgetting gate |
| **v3** | `legacy/temper_v3/v3/`, `legacy/genomes_legacy/default.json`, `legacy/docs_legacy/v3-comparison.md` | Survival 44.1%–47.7% vs 100% reference; **`consolidation: +0.00 pp`**, **`fast_drive: +0.00 pp`**, **`rewiring: -1.10 to -1.39 pp`**; champion `g008833-018` scored 49.9% (chance) on swap; blind button-1 habit scored 37.2% vs 38.4% | Monotonic positive-only synapses (`+0.25` trace, `+0.1*trace` weight, `[0,1]`) saturated without LTD or error gating; random distress rewiring barred from sensor/output edges; pure-Python dict/Counter loops burned 8h for ~15-neuron circuits |
| **v3.1** | `legacy/temper_v3/v31/`, `legacy/docs_legacy/v3.1-comparison.md` | Both `g008833-018` and 23-unit actor-critic RNN died at 88 ticks (`0.0%` comfort) in stage-4 room; designed the Identical-Twin Opposite-Experience protocol | Provided the decisive Twin-Test diagnostic adopted directly into Temper v4 Gate 1 |
