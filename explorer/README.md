# Temper v3 explorer

A local web app for exploring the v3 AC-room experiment: the fixed-wiring and live-rewiring eight-hour runs, the rewiring branches α/β, and the stage 4 endurance record.

```sh
python3 explorer/build.py          # precompute caches into explorer/.cache (about 10–20 minutes on 8 cores)
python3 explorer/server.py --port 4111
```

The server needs only the Python standard library and the project's own `temper` package. It binds to `0.0.0.0` by default; pass `--host 127.0.0.1` to keep it local.

## Pages

- **Findings**: the six data-backed conclusions, each linked to its evidence.
- **Evolution**: any per-generation metric for all arms (training scores, recovered circuit size and threshold, rule genes, live edits), with smoothing, stage strip and CSV export.
- **Held-out**: all controllers on the same 5,184 locked rooms. Survival with Wilson intervals, stage × panel heatmap, death causes, room-condition splits, head-to-head McNemar tests and paired ablations.
- **Endurance**: the stage 4 record: 1,120 deaths, the champion vs its parent, its full 500,000-tick lifetime (zoomable), and a 200-room generalization sweep.
- **Lineage**: every evaluated controller with parent, teacher, rule and scores, plus direct ancestry.
- **Circuits**: the inherited wiring of any controller, with the diff against its parent.
- **vs Regression**: the evolved controllers against the project's ridge-regression controller (`temper/regression.py`, saved in `runs/v3-regression-only`) on the same 5,184 rooms. Covers head-to-head tests, stage × panel heatmaps, training experience, the learned weights and stage 4. Note that it is ridge (linear least squares) regression, not logistic regression.
- **Room lab**: live simulation of any controller (or baseline) in any room, with spike raster, device timeline and synaptic memory.
- **Runs & data**: timeline, settings, integrity checks and the original report files.

## What `build.py` computes

Everything under `runs/` is opened read-only.

| Step | Output | What it does |
|---|---|---|
| generations | `generations.json` | Elite and population aggregates per generation from each run's SQLite log. |
| topology | `topology.json`, `elites-*.sqlite3` | Re-breeds every generation from the founders (mirroring `temper.v3.observe.recover`), checks each lineage row and the final checkpoint, and stores elite circuits plus population snapshots every 50 generations, so any controller can be rebuilt in about a second. |
| life | `life.json`, `life.bin` | Replays the endurance champion in its record room to 500,000 ticks. |
| heldout | `heldout.json` | Re-runs the rewiring finalists and baselines on the original 576 locked batches (and checks the totals against `results.json`), then runs the fixed-wiring finalists, the stage 3 passer and the champion on the same rooms. Paired ablations run on the first 96 batches. |
| regression | `regression.json` | Runs the saved ridge-regression model on all 576 locked batches (checking the first 64 against `cases.jsonl`) and on the stage 4 rooms. It also replays the random-exploration rollouts the model was fitted on, and totals the evolutionary arms' selection experience. |
| endurance | `endurance.json` | 200 fresh stage 4 rooms, capped at 5,000 ticks, for every controller and baseline. |

`--only STEP …` runs selected steps; `--force STEP` (or `--force all`) recomputes existing outputs. Before the evaluation steps run, the build checks that the explorer's spike-recording simulator (`sim.py`) matches `temper.v3.trials.lifetime` exactly.
