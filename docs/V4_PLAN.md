# Temper v4 — Clean-Slate Research Restructure Plan

## Goal Description

Across versions `v1`, `v2`, `v3`, and `v3.1`, Temper explored two opposite extremes — **hand-wired 8-population cognitive scaffolding** (`legacy/ng/v2`) and **bare direct-encoded Boolean circuits with additive-only synapses** (`legacy/temper_v3/v3`) — and exposed hard, reproducible bottlenecks documented in `reports/v2/limitations.md`, `runs/v3-eight-hour/report.md`, and `legacy/docs_legacy/v3-comparison.md`.

Synthesizing all 48 papers in `../NeuroGenesis_Research_Paper_Kit/NeuroGenesis_Consolidated_Research_Report.md` shows that **every failure observed in v1–v3.1 was mathematically predictable** and has a concrete, research-backed replacement. Temper v4 makes a **clean break** from previous implementations:

- **Archive, don't patch:** Move `ng/`, `temper/` (v3/v3.1), old configs/genomes/explorer/scripts/tests into read-only `legacy/` on branch `v4/temper` while leaving historical `runs/` (Git LFS) and `reports/` completely untouched.
- **Follow a new research-native path:** Build `src/temper/` from scratch around a **6-Layer Unified Bio-Plastic Architecture** using **Vectorized NumPy** (for 50×–200× faster batched evolutionary/plastic rollouts on 4 CPU cores) + **PyTorch (CPU)** (for differentiable plasticity `#15`, Titans surprise-gated memory `#34`, ICM curiosity `#42`, and fair autograd RNN / Tiny-Transformer baselines).
- **Enforce falsifiable Proof Gates:** Never run an 8-hour opaque evolution job on unverified components again. Each architectural layer must clear an automated, causally ablated **Proof Gate (Gates 0–4)** across a **4-domain transfer suite** before the next layer builds on top.

### What We Drop vs. What Replaces It

| Legacy v1–v3.1 Pattern (Dropped) | Observed Failure | Temper v4 Replacement (Research Basis) |
| :--- | :--- | :--- |
| Monotonic positive-only synapses (`legacy/temper_v3/memory.py`: `+0.25` trace, `+0.1*trace` weight, `[0,1]`) | `consolidation: +0.00 pp`, `fast_drive: +0.00 pp`; champion scored 49.9% (chance) on swap | **Signed, error/surprise-gated local plasticity** (anti-Hebbian suppression + silent-pathway recruitment) + **per-neuron L2/Oja normalization** (`#05, #18, #27-actual`) |
| Decoupled fast/slow memory without bidirectional coupling or forgetting gate (`legacy/ng/v2/memory.py`) | 1,000-distractor retention collapsed to `30.0%`; 5-room continual stream dropped `-33.0 pp` | **Benna-Fusi Bidirectional Multi-Timescale Synaptic Cascade** ($u_1 \leftrightarrow \dots \leftrightarrow u_m$, almost-conserved $\sum C_k u_k$) + **active forgetting gate** + **Continuum Memory System (CMS)** (`#34, #35, #39`) |
| Co-evolving fixed initial weights/wiring on `fixed`-mode rooms (`legacy/temper_v3/v3/brain.py`) | Blindly pressing button 1 every 4 ticks (`37.2%`) matched evolved champion (`38.4%`); inheriting v2 lifetime weights gave `0.0%` | **Strict *tabula rasa* weight re-initialization** at birth + **Identical-Twin Opposite-Experience Gate** + logical-negation hold-outs (`#01, #02, #03, #05`) |
| Random distress-biased rewiring barred from sensor/output edges (`legacy/genomes_legacy/default.json`) | `rewiring: -1.10 to -1.39 pp` (structural edits hurt survival) | **Compact Indirect Developmental Program (NDP/LNDP)** + **Spontaneous Activity** + **SMGrNN edge-volatility relay mitosis & stalled pruning** + **wiring-cost modularity** + **I/O path guardrail** (`#04, #10*, #13, #29, #45, #46`) |
| Pure-Python dict/Counter triple-nested loops + tangled `ng/` & `temper/` packages | 8 hours on 4 cores for ~15-neuron Boolean circuits; `pyproject.toml` didn't even package `temper` | **Batched masked-matrix NumPy + PyTorch CPU** under single `src/temper/` package with `OPENBLAS_NUM_THREADS=1` per worker (`#48b` Ch. 8) |
| Single static thermal curriculum + hand-wired 8-module scaffold | Multi-room generalization `22.5%`; zero cross-domain evidence | **4-Domain Transfer Suite** (Thermal, Cognitive DMS/XNOR `#02`, Seasonal Foraging `#05`, 1,000-Distractor Palimpsest `#39`) + **Goldilocks POET/DTG Autocurriculum** (`#26, #28`) |

---

## Six-Layer Temper v4 Architecture

1. **Layer 0 — Vectorized Masked Neural Substrate (`src/temper/substrate/`):**
   - `graph.py`: Dynamic graph capacity $N_{\max}$ with active-node mask, node roles (`SENSORY`, `ASSOCIATION`, `SCHEMA`, `MODULATORY`, `MOTOR`), 2D coordinates for wire-length cost (`#10*`), and BFS `has_io_paths()` guardrail preventing disconnected motor ports or empty-graph collapse (`#13`).
   - `dynamics.py`: Batched NumPy CTRNN (`x_{t+1} = (1 - alpha)*x_t + alpha*(r_t @ W_eff.T + b + xi_t)`, `r_t = tanh(x_t)`) with switchable LIF spiking mode (`lif`) and strict *tabula rasa* lifetime initialization.
   - `homeostasis.py`: DreamerV3 `symlog`/`symexp` & running 5th–95th percentile normalization (`#44`), per-postsynaptic-neuron L2 incoming weight normalization (`#05` Eq. 4), and Oja stabilization (`#18`).

2. **Layer 1 — Local Epigenetic Plasticity & Multi-Timescale Synapses (`src/temper/plasticity/`):**
   - `cascade.py`: **Benna-Fusi Bidirectional Multi-Timescale Cascade (`#39`)** using exact `m x m` (`5 x 5`) matrix-exponential transition `expm(L * dt)` for unconditional numerical stability, exponentially spaced capacities $C_k = C_0 \beta^k$ and conductances $g_k = g_0 \beta^{-k}$, single slow leak (`forget_rate` `#34`), event-triggered stepping, and direct salience injection into $U_2$.
   - `rules.py`: `ErrorGatedABCDRule` (split positive/negative modulators + silent-post recruitment `(1 - |post|) * pre` `#05` + optional positive quiescence), `NodePerturbationRule` (`#02`), and `BioRandomFeedbackRule` (`#18`).
   - `differentiable.py`: PyTorch CPU `DifferentiablePlasticLayer` (`#15`) and `TitansSurpriseMemory` (`#34` surprise momentum + forgetting gate).

3. **Layer 2 — Developmental Self-Assembly & Structural Plasticity (`src/temper/development/`):**
   - `ndp.py`: Compact size-invariant Neural Developmental Program (`#29, #13, #04, #10*`) generating node embeddings, sparse wire-length-regularized initial topology, and per-synapse plasticity motifs.
   - `spontaneous.py`: Learnable Ornstein-Uhlenbeck Spontaneous Activity phase (`#13`) pre-organizing functional attractors prior to sensory birth.
   - `structural.py`: Autoplastic stability gate (`#45`) + SMGrNN edge-volatility relay mitosis (`#46` Eq. 4: inserts small-weight parallel relay `pre -> h_new -> post` while preserving `pre -> post`, permitted across sensory, hidden, and motor edges) + interleaved stalled-edge pruning and orphan apoptosis preserving `has_io_paths`.

4. **Layer 3 — Continuum Memory & Schema Protection (`src/temper/memory/`):**
   - `cms.py`: `K=3` nested Continuum Memory System (`#35`) updating at chunk schedules `(1, 8, 64)` + online Synaptic Intelligence (`#33`) path-integral consolidation.
   - `schema.py`: Hierarchical partitioning (`#36`) isolating rapidly plastic upstream sensorimotor interfaces from slower, topologically protected downstream schema circuits.

5. **Layer 4 — Homeostatic Drive & Controllable Curiosity (`src/temper/world_model/`):**
   - `drive.py`: Keramati-Gutkin (`#37*`) physiological drive reduction + DreamerV3 (`#44`) symlog/percentile RPE neuromodulator shared identically across all domains.
   - `curiosity.py`: PyTorch CPU Inverse+Forward Intrinsic Curiosity Module (`#42` ICM) filtering out uncontrollable noise ("Noisy TV" immunity).

6. **Layer 5 — Goldilocks Autocurriculum, QD, Reports & Decoupled Explorer (`src/temper/worlds/dtg.py`, `evolution/`, `eval/`, `explorer/`):**
   - `worlds/dtg.py` + `evolution/qd.py`: POET PATA-EC + XLand Dynamic Task Generation filtering into the Goldilocks band (`0.20 <= mean_score <= 0.85`) + 2D MAP-Elites archive (`#26, #28`).
   - `eval/report.py` + `explorer/`: Self-contained Markdown + Matplotlib reports in `reports/v4/` and a strictly read-only HTTP + HTML/Canvas viewer.

---

## 4-Domain Transfer Suite & Progressive Proof Gates

| Gate | Command | Target Runtime (4-Core CPU) | Hard Pass Criteria |
| :--- | :--- | :---: | :--- |
| **Gate 0** | `python -m temper gate 0 --out runs/v4/gate0` | `< 30 s` | Batched CTRNN `>= 50x` faster than scalar Python reference; Oracles `>= 95%` on all 4 worlds; Twin-Test newborn-reset leak check `= 0.0%`; habit/random baselines verified at chance. |
| **Gate 1** | `python -m temper gate 1 --out runs/v4/gate1` | `3–10 min` | **(a)** Identical-Twin Opposite-Experience pair accuracy `>= 85%`, collapsing to `<= 10%` under `plasticity_off_before_exposure`; **(b)** Post-swap recovery beats constant/random habits & benchmarks vs matched PyTorch RNN/Tiny-Transformer; **(c)** 1,000-distractor Palimpsest `>= 80%` (vs v2's `30%`) and beats `cascade_m1` (`95% CI > 0`). |
| **Gate 2** | `python -m temper gate 2 --out runs/v4/gate2` | `10–20 min` | **(a)** NDP+SA grows valid modular graphs with wiring cost `< 60%` of dense control & zero empty-graph collapses; **(b)** SMGrNN volatility rewiring achieves positive paired swap advantage (`rewiring ON - OFF_at_shift > 0`, seed-level `95% CI > 0`, reversing v3's `-1.39 pp`) with bounded growth. |
| **Gate 3** | `python -m temper gate 3 --out runs/v4/gate3` | `15–25 min` | **(a)** 5-room continual stream drop `< 10 pp` (vs v2's `-33 pp`) + wall-avoidance schema intact across seasonal flips; **(b)** Frozen genome transfers without re-evolution to held-out **DMS/XNOR (`#02`)** and **Foraging (`#05`)** strictly above chance & fixed-weight controls. |
| **Gate 4** | `python -m temper gate 4 --out runs/v4/gate4` | `20–30 min` | Goldilocks DTG + QD archive outperforms static-curriculum evolution on strictly held-out OOD worlds (`95% CI > 0`); report & interactive explorer render live replays, cascade traces, and topology diffs. |
