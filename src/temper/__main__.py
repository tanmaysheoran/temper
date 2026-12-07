"""Temper v4 CLI entry point."""

from __future__ import annotations

import argparse
import json

from temper.eval import generate_report, run_gate_0, run_gate_1, run_gate_2, run_gate_3, run_gate_4
from temper.evolution import pin_cpu_threads
from temper.explorer import serve_explorer
from temper.substrate import benchmark_substrate_vs_scalar


def main(argv: list[str] | None = None) -> int:
    pin_cpu_threads()
    parser = argparse.ArgumentParser(prog="python -m temper", description="Temper v4 Research CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("bench-speed", help="Benchmark batched vectorized substrate vs scalar Python loop")

    p_gate = sub.add_parser("gate", help="Run a falsifiable Proof Gate (0..4)")
    p_gate.add_argument("number", type=int, choices=(0, 1, 2, 3, 4))
    p_gate.add_argument("--out", required=True, help="Output directory under runs/v4/")
    p_gate.add_argument("--seed", type=int, default=4042)
    p_gate.add_argument("--seeds", type=int, default=4)
    p_gate.add_argument("--generations", type=int, default=35)
    p_gate.add_argument("--population", type=int, default=24)
    p_gate.add_argument("--workers", type=int, default=4)

    p_rep = sub.add_parser("report", help="Generate Markdown report and figures from a run directory")
    p_rep.add_argument("run_dir", help="Run directory containing gate*_summary.json / run.sqlite3")
    p_rep.add_argument("--out", default=None, help="Output report directory (defaults to reports/v4/<run_name>)")

    p_exp = sub.add_parser("explore", help="Start read-only web Explorer serving runs/v4/")
    p_exp.add_argument("--runs-root", default="runs/v4", help="Root directory containing run folders")
    p_exp.add_argument("--host", default="127.0.0.1")
    p_exp.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)
    if args.cmd == "bench-speed":
        res = benchmark_substrate_vs_scalar()
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "report":
        out = generate_report(args.run_dir, args.out)
        print(json.dumps({"report": str(out)}, indent=2))
        return 0

    if args.cmd == "explore":
        serve_explorer(runs_root=args.runs_root, host=args.host, port=args.port)
        return 0

    if args.cmd == "gate":
        if args.number == 0:
            res = run_gate_0(args.out, root_seed=args.seed)
        elif args.number == 1:
            res = run_gate_1(
                args.out,
                root_seed=args.seed,
                n_seeds=args.seeds,
                generations=args.generations,
                population=args.population,
                workers=args.workers,
            )
        elif args.number == 2:
            res = run_gate_2(
                args.out,
                root_seed=args.seed,
                n_seeds=args.seeds,
                generations=min(args.generations, 16),
                population=min(args.population, 20),
                workers=args.workers,
            )
        elif args.number == 3:
            res = run_gate_3(
                args.out,
                root_seed=args.seed,
                n_seeds=args.seeds,
                generations=min(args.generations, 10),
                population=min(args.population, 16),
                workers=args.workers,
            )
        else:
            res = run_gate_4(
                args.out,
                root_seed=args.seed,
                n_seeds=args.seeds,
                generations=min(args.generations, 14),
                population=min(args.population, 16),
                workers=args.workers,
            )
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
