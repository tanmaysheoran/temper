# NeuroGenesis

Evolutionary Spiking Neural Networks with Continual Learning and Associative Memory in a simulated thermal homeostasis room.

## Architecture

- **`ng/model.py`**: Configurable thermal room (`Room`: initial 44 °C, target 24 °C, acceptable band 23–25 °C, ambient temperature, leakage, inertia, AC/heater rates, noise, action delays, master switch, device energy) and modular `Hybrid` agent.
- **`ng/neural.py`**: First-principles delayed Leaky Integrate-and-Fire (`Circuit`) with Dale-signed excitatory/inhibitory synapses, axonal delays, STDP/Hebbian/R-STDP/three-factor/homeostatic local plasticity, structural rewiring, and sparse cue-gated fast/slow `SynapticMemory` with salience-weighted offline replay.
- **`ng/baselines.py`**: All 10 comparative baselines (`random`, `oracle`, `tabular`, `ann`, `stdp`, `rstdp`, `lookup`, `fast`, `fast_slow`, `evolved`), all 5 local learning rules, and all 9 ablations.
- **`ng/probes.py`**: Controlled Experiments A (one/few-shot binding), C (goal-directed transfer), D (retention after 10/100/1,000 distractors), E (mapping adaptation), F (delayed consequences), G (compositional master power switch), and H (structured symbolic instruction).
- **`ng/evolution.py`**: Multi-objective generational search over 21 architectural and plasticity genes with Pareto preservation, selection-validation isolation, and per-generation atomic checkpoints.
- **`ng/store.py` & `ng/evaluate.py`**: Disjoint development/validation/test permutation registry, SQLite + compressed NPZ archive, and chunked full-resolution neural activity recording.
- **`ng/robustness.py`**: Paired causal intervention assays (`intact`, `erased`, `shuffled`) under drift, sensor noise, and delayed/interleaved actions.
- **`ng/report.py`**: Generates `reports/final_report.{md,html,pdf}`, `reports/experiment_summary.csv`, `reports/generation_summary.csv`, and `reports/best_architecture.json`.
- **`ng/dashboard.py` & `ng/web/`**: Local loopback interactive visualization dashboard with live room, animated spike propagation, neuron/synapse inspector, memory event log, checkpoint loader, and generation curves.

## Quickstart

```bash
# Run tests
.venv/bin/python -m pytest -q

# Execute full study (evolution + held-out baselines, probes A–H, ablations, weight inheritance, robustness, reports)
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m ng.run --config configs/study.json

# Resume from latest generation checkpoint
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m ng.run --resume runs/<run-id>

# Regenerate reports from an immutable run archive
.venv/bin/python -m ng.report runs/<run-id> --out reports

# Launch local interactive dashboard
.venv/bin/python -m ng.dashboard --port 8765
```
