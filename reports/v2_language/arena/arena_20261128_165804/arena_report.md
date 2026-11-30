# Parallel 3-Brain Architecture Arena (`arena_20261128_165804`)

- **Hardcoded Voice Anchor**: `Sara (proplus-Sara.mp3)` (`F0=161.62 Hz`, range `129.03–213.33 Hz`).
- **Parallel Scale**: `350` alphabet cycles + `5,000` baby-talk turns executed in **three parallel worker processes** in `154.76s`.

All three brains use the same curriculum, a 320-unit lexicon, and seed 2026. Caregiver echoes are disabled. Sara’s pitch range and harmonic profile shape the audible output. The interpreter scores the model’s internal acoustic representation.

The final prompted test has one reply for each of 12 words across three held-out speaker personas. Prompted DTW measures similarity to the closest vocabulary word. An exact hit also requires that word to match the prompt and pass the proto-word criterion.

## Head-to-Head Summary (Evaluated on 3 Unseen Visitor Voices)

| Brain Architecture | Alpha Top-1/Top-3 | Prompted DTW | Proto Rate | Exact Word | Spont. DTW | Spont. Proto | Alpha Ret. Top-1 | DA+ Bursts | DA− Bursts | No-Go Repels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Brain A · Baseline V2** | 55.1% / 69.3% | **0.392** | 0.0% | 0.0% | **0.379** | 0.0% | 44.0% | 0 | 0 | 0 |
| **Brain B · Positive DA+ Loop** | 55.1% / 69.3% | **0.363** | 0.0% | 0.0% | **0.377** | 0.0% | 44.0% | 15 | 0 | 0 |
| **Brain C · Dual DA+ / DA− Loop** | 55.1% / 69.3% | **0.455** | 0.0% | 0.0% | **0.376** | 0.0% | 44.7% | 303 | 9,496 | 8,662 |

![3-Brain Parallel Arena](figures/fig6_parallel_3brain_arena.png)
