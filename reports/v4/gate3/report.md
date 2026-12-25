# Temper v4 Report — `gate3`

## Gate 3 — **PASSED** (`68.61s`)

```json
{
  "gate": 3,
  "passed": true,
  "elapsed_s": 68.61489966500085,
  "continual_5room_drop_mean": 0.08072916666666669,
  "continual_5room_cms_after5_mean": 0.9192708333333334,
  "continual_5room_flat_after5_mean": 0.4635416666666667,
  "continual_cms_vs_flat_ci": {
    "mean": 0.45572916666666663,
    "ci_low": 0.3932291666666666,
    "ci_high": 0.5,
    "n": 4
  },
  "schema_vs_upstream_drift_ratio_mean": 0.24893957058202185,
  "transfer_dms_acc": 0.675390625,
  "transfer_dms_ci": {
    "mean": 0.675390625,
    "ci_low": 0.6328125,
    "ci_high": 0.71796875,
    "n": 4
  },
  "transfer_dms_no_plast_mean": 0.519140625,
  "transfer_dms_vs_no_plast_ci": {
    "mean": 0.15625,
    "ci_low": 0.10195312499999992,
    "ci_high": 0.19882812500000002,
    "n": 4
  },
  "transfer_foraging_purity": 0.602429044535923,
  "transfer_foraging_ci": {
    "mean": 0.602429044535923,
    "ci_low": 0.5825233671995469,
    "ci_high": 0.615602394770286,
    "n": 4
  },
  "transfer_foraging_no_plast_mean": 0.47406161512532624,
  "transfer_foraging_vs_no_plast_ci": {
    "mean": 0.12836742941059687,
    "ci_low": 0.09812822903217362,
    "ci_high": 0.15422430707521856,
    "n": 4
  },
  "icm_surprise_ratio_mean": 2.465405101654679
}
```

![Gate Scorecard](figures/gate_scorecard.png)
![Evolution Curves](figures/evolution_curves.png)
