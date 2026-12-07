"""Temper v4 CLI entry point."""

from __future__ import annotations

import argparse
import json

from temper.eval import run_gate_0, run_gate_1, run_gate_2, run_gate_3
from temper.evolution import pin_cpu_threads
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

    args = parser.parse_args(argv)
    if args.cmd == "bench-speed":
        res = benchmark_substrate_vs_scalar()
        print(json.dumps(res, indent=2))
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
                generations=min(args.generations, 12),
                population=min(args.population, 16),
                workers=args.workers,
            )
        else:
            raise NotImplementedError(f"Gate {args.number} will be added in Phase 5")
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
