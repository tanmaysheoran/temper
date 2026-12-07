# Temper v4

**Self-assembling, multi-timescale plastic autonomous neural architecture** — built from first principles around the 48-paper literature synthesis in [`NeuroGenesis_Consolidated_Research_Report.md`](../NeuroGenesis_Research_Paper_Kit/NeuroGenesis_Consolidated_Research_Report.md).

Previous attempts (`v1`–`v3.1`) are preserved read-only in [`legacy/`](legacy/README-legacy.md). Historical run databases (`runs/`, Git LFS) and historical reports (`reports/`) remain untouched in place; all v4 runs and reports write strictly to `runs/v4/` and `reports/v4/`.

## Architecture (6-Layer Bio-Plastic Stack)

- **Layer 0 (`temper.substrate`)**: Vectorized masked-matrix CTRNN / switchable LIF dynamics, DreamerV3 `symlog`/percentile normalization, per-neuron L2 synaptic competition, and an enforced `has_io_paths` reachability guardrail.
- **Layer 1 (`temper.plasticity`)**: *Tabula-rasa* birth initialization, signed error-gated ABCD + silent-pathway recruitment + node-perturbation + random-feedback local rules, Benna-Fusi bidirectional multi-timescale cascades (`expm` exact transition) with active forgetting, and PyTorch CPU differentiable plasticity / Titans surprise memory.
- **Layer 2 (`temper.development`)**: Size-invariant Neural Developmental Program (NDP), Ornstein-Uhlenbeck pre-experience spontaneous activity, Autoplastic stability gating, and SMGrNN edge-volatility parallel relay mitosis + stalled-edge pruning.
- **Layer 3 (`temper.memory`)**: Multi-frequency Continuum Memory System (`K=3`, online Synaptic Intelligence) + hierarchical schema protection isolating upstream sensorimotor plasticity from downstream invariant schemas.
- **Layer 4 (`temper.world_model`)**: Keramati-Gutkin drive reduction + symlog RPE neuromodulation and a PyTorch CPU Inverse/Forward Intrinsic Curiosity Module (ICM).
- **Layer 5 (`temper.worlds.dtg`, `temper.evolution`, `temper.eval`, `temper.explorer`)**: Goldilocks POET/DTG autocurriculum, 2D MAP-Elites QD, Antithetic OpenAI-ES / CMA-ES, paired causal Proof Gates (`0`–`4`), Markdown + Matplotlib reports, and a decoupled read-only interactive explorer.

## Quickstart

```bash
# Run deterministic unit & invariant tests
OPENBLAS_NUM_THREADS=1 .venv/bin/pytest tests/v4 -v

# Verify vectorized CPU speedup
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m temper bench-speed

# Run progressive Proof Gates (0 -> 4)
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m temper gate 0 --out runs/v4/gate0
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m temper gate 1 --out runs/v4/gate1
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m temper gate 2 --out runs/v4/gate2
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m temper gate 3 --out runs/v4/gate3
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m temper gate 4 --out runs/v4/gate4

# Generate reports and launch read-only explorer
.venv/bin/python -m temper report runs/v4/gate1
.venv/bin/python -m temper explore runs/v4 --port 8765
```

See [`docs/V4_PLAN.md`](docs/V4_PLAN.md) for the full design and Proof-Gate pass criteria.
