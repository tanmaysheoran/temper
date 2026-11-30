# NeuroGenesis V2 — Executive Summary

- **Run ID**: `v2-overnight-e04ca71d440a` | **Individuals Evaluated**: `28,672` across `448` seed-generations (`5` independent seeds)
- **Locked Held-Out Episodes (Champion)**: `1,100`
- **Overall Champion**: `s4_g00081_i042` (Seed 4, Gen 81, `611` units, fast rule `spike_binding`, neuron `adex`)

## Pre-Registered Milestone Verdicts (Not Retroactively Lowered)

| Milestone | Pre-Registered Target | Observed Result | Verdict |
|---|---|---|---|
| A — Neural Autonomy | Primary agent acts without external action ranking/forecasting | Autonomy L3; disable_spiking L1=0.0% | **MET** |
| B — One-Shot Memory | >=90% 1-2 shot recall on fresh environments | 1-shot=100.0%, 2-shot=100.0% | **MET** |
| C — Homeostatic Competence | >=90% held-out L1 thermal success | L1=89.4% (95% CI 85.8%-92.2%, n=350) | **NOT MET** |
| D — Long-Term Retention | >=90% retention after 1,000 distractors | 1,000 distinct distractors=30.0% | **NOT MET** |
| E — Delayed Causality | >=85% recall under delayed interleaved actions | Recall=96.2%, AC choice=98.3% (n=120) | **MET** |
| F — Generalization | >=85% unseen multi-room / continuous generalization | L3 multi-room=22.5%, L5 continuous=82.5% | **NOT MET** |
| G — Continual Learning | Acquire multi-room knowledge without catastrophic collapse | Immediate=100.0%, After 5 rooms=67.0% (drop=33.0pp) | **PARTIAL / NOT MET** |
| H — Causal Neural Contribution | Interventions prove memory, prediction, & spiking motor are causal | ΔL1: no_spk=-91.7pp, no_fast=-87.5pp, no_pred=-91.7pp | **MET** |
