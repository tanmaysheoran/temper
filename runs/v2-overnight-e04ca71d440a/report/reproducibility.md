# NeuroGenesis V2 — Reproducibility Manifest

- **Run ID**: `v2-overnight-e04ca71d440a`
- **Git Commit**: `03bad36ff9bacd8d3d9ce1f33863703267903480`
- **Source SHA-256**: `c8a7863e6932c95c80f00faf2e51564f58325014f7e7f02c8138f38f1dc84d6a`
- **Platform**: `Linux-6.12.117+deb13-amd64-x86_64-with-glibc2.41` | **CPU Cores**: `8` | **GPU**: `None (CPU-only)`
- **Python**: `3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0]`
- **Dependencies**: `{"markdown": "3.11.4", "matplotlib": "3.11.2", "numpy": "2.5.5", "pytest": "9.2.0", "reportlab": "5.1.2"}`

## Exact CLI Commands
```bash
python -m ng.run --config configs/v2_smoke.yaml
python -m ng.run --config configs/v2_overnight.yaml
python -m ng.run --resume runs/v2-overnight-e04ca71d440a
python -m ng.status runs/v2-overnight-e04ca71d440a
python -m ng.report runs/v2-overnight-e04ca71d440a
```
