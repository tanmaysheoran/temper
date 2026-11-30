# Temper v3 results

Completed generations: 8735. Completed locked batches: 576 of nine matched rooms per controller and condition.

Training reached stage 3 of 3. Promotion records are in `results.json`.

## Held-out results

| Controller | Survival | Time in comfort | Mean excursion (°C) | Neural cost¹ | Device energy¹ |
|---|---:|---:|---:|---:|---:|
| g000525-005 (Pareto) | 44.1% | 13.6% | 6.02 | 8376.98 | 64.80 |
| g003498-004 (Pareto) | 47.7% | 7.5% | 5.87 | 10608.41 | 60.78 |
| idle | 24.5% | 0.0% | 7.88 | — | 0.00 |
| random | 27.7% | 2.4% | 7.07 | — | 86.58 |
| reference | 100.0% | 66.8% | 0.67 | — | 55.32 |

¹ Costs average over surviving trials. Pareto ranking credits cost only for full-suite survivors.
Neural cost and room energy are separate simulation units. The reference baseline knows the panel mapping.

## Paired interventions

Positive differences mean enabling the mechanism helped on these seeds. Zero means no measured change.

| Brain | Enabled mechanism | Survival difference (pp) | Comfort difference (pp) |
|---|---|---:|---:|
| g000525-005 | short_term | +0.37 | -0.10 |
| g000525-005 | fast_drive | +0.00 | +0.00 |
| g000525-005 | consolidation | +0.00 | +0.00 |
| g000525-005 | rewiring | -1.10 | -1.04 |
| g000525-005 | sharing | -0.06 | -0.19 |
| g003498-004 | short_term | +0.91 | -0.02 |
| g003498-004 | fast_drive | +0.00 | +0.00 |
| g003498-004 | consolidation | +0.00 | +0.00 |
| g003498-004 | rewiring | -1.39 | -0.37 |
| g003498-004 | sharing | +0.42 | -0.00 |

See `results.json` for individual stage/panel strata, injury causes, edit and resource counts.
The locked set orders only the finalists selected by validation. Deltas are descriptive paired means.
Stages below the training mastery criterion: 3.

## Replay

- `python3 -m temper.v3 replay 'runs/v3-eight-hour' g000525-005`
- `python3 -m temper.v3 replay 'runs/v3-eight-hour' g003498-004`
