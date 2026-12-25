# Temper v4 Report — `gate1`

## Gate 1 — **PASSED** (`457.35s`)

```json
{
  "gate": 1,
  "passed": true,
  "elapsed_s": 457.3543608470354,
  "twin_intact_ci": {
    "mean": 0.9843749999999999,
    "ci_low": 0.9791666666666666,
    "ci_high": 0.9947916666666666,
    "n": 4
  },
  "twin_no_plast_mean": 0.0,
  "twin_newborn_reset_mean": 0.0,
  "twin_causal_delta_ci": {
    "mean": 0.9843749999999999,
    "ci_low": 0.9791666666666666,
    "ci_high": 0.9947916666666666,
    "n": 4
  },
  "swap_intact_ci": {
    "mean": 0.6552734375,
    "ci_low": 0.611328125,
    "ci_high": 0.69921875,
    "n": 4
  },
  "swap_rnn_mean": 0.59326171875,
  "palimpsest_1000_m5_mean": 0.8359375,
  "palimpsest_1000_m1_mean": 0.5,
  "palimpsest_m5_vs_m1_ci": {
    "mean": 0.3359375,
    "ci_low": 0.2578125,
    "ci_high": 0.40625,
    "n": 4
  },
  "foraging_quiesce_pos_purity": 0.5566108648763005,
  "foraging_symmetric_purity": 0.578483662143257
}
```

![Gate Scorecard](figures/gate_scorecard.png)
![Palimpsest Recall](figures/palimpsest_snr.png)
![Evolution Curves](figures/evolution_curves.png)
