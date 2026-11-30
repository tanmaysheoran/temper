# Temper v3 results

Completed generations: 2. Completed locked batches: 1 of nine matched rooms per controller and condition.

Training reached stage 1 of 3. Promotion records are in `results.json`.

## Held-out results

| Controller | Survival | Time in comfort | Mean excursion (°C) | Neural cost¹ | Device energy¹ |
|---|---:|---:|---:|---:|---:|
| g000000-002 (Pareto) | 33.3% | 3.2% | 7.26 | 3880.79 | 43.83 |
| g000000-003 (Pareto) | 55.6% | 0.0% | 7.15 | 2207.97 | 8.30 |
| idle | 77.8% | 0.0% | 7.86 | — | 0.00 |
| random | 55.6% | 2.8% | 7.60 | — | 39.73 |
| reference | 100.0% | 61.6% | 0.85 | — | 29.03 |

¹ Costs average over surviving trials. Pareto ranking credits cost only for full-suite survivors.
Neural cost and room energy are separate simulation units. The reference baseline knows the panel mapping.

## Paired interventions

Positive differences mean enabling the mechanism helped on these seeds. Zero means no measured change.

| Brain | Enabled mechanism | Survival difference (pp) | Comfort difference (pp) |
|---|---|---:|---:|
| g000000-002 | short_term | +0.00 | +0.00 |
| g000000-002 | fast_drive | +0.00 | +0.00 |
| g000000-002 | consolidation | +0.00 | +0.00 |
| g000000-002 | rewiring | +0.00 | -0.23 |
| g000000-002 | sharing | +0.00 | -0.69 |
| g000000-003 | short_term | -22.22 | -0.69 |
| g000000-003 | fast_drive | -11.11 | -1.16 |
| g000000-003 | consolidation | +0.00 | +0.00 |
| g000000-003 | rewiring | -11.11 | +0.00 |
| g000000-003 | sharing | +11.11 | +0.00 |

See `results.json` for individual stage/panel strata, injury causes, edit and resource counts.
The locked set orders only the finalists selected by validation. Deltas are descriptive paired means.
Stages below the training mastery criterion: 1, 2, 3.

## Replay

- `python3 -m temper.v3 replay 'runs/v3-smoke-verified' g000000-002`
- `python3 -m temper.v3 replay 'runs/v3-smoke-verified' g000000-003`
