# NeuroGenesis V2 — Executive Summary

- **Run ID**: `v2-smoke-8b5750f8f98b` | **Individuals Evaluated**: `32` across `4` seed-generations (`2` independent seeds)
- **Locked Held-Out Episodes (Champion)**: `64`
- **Overall Champion**: `s1_g00000_i007` (Seed 1, Gen 0, `987` units, fast rule `dendritic_coincidence`, neuron `lif`)

## Pre-Registered Milestone Verdicts (Not Retroactively Lowered)

| Milestone | Pre-Registered Target | Observed Result | Verdict |
|---|---|---|---|
| A — Neural Autonomy | Primary agent acts without external action ranking/forecasting | Autonomy L3; disable_spiking L1=0.0% | **MET** |
| B — One-Shot Memory | >=90% 1-2 shot recall on fresh environments | 1-shot=100.0%, 2-shot=100.0% | **MET** |
| C — Homeostatic Competence | >=90% held-out L1 thermal success | L1=33.3% (95% CI 13.8%-60.9%, n=12) | **NOT MET** |
| D — Long-Term Retention | >=90% retention after 1,000 distractors | 1,000 distinct distractors=0.0% | **NOT MET** |
| E — Delayed Causality | >=85% recall under delayed interleaved actions | Recall=100.0%, AC choice=100.0% (n=8) | **MET** |
| F — Generalization | >=85% unseen multi-room / continuous generalization | L3 multi-room=25.0%, L5 continuous=83.3% | **NOT MET** |
| G — Continual Learning | Acquire multi-room knowledge without catastrophic collapse | Immediate=100.0%, After 5 rooms=50.0% (drop=50.0pp) | **PARTIAL / NOT MET** |
| H — Causal Neural Contribution | Interventions prove memory, prediction, & spiking motor are causal | ΔL1: no_spk=-25.0pp, no_fast=-25.0pp, no_pred=-25.0pp | **PARTIAL** |
