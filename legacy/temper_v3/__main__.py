import argparse
import sys

from .genome import Genome, load_genome


def _table(headers, rows):
    lines = [headers, *rows]
    widths = [max(map(len, column)) for column in zip(*lines)]
    for line in lines:
        print("  ".join(value.ljust(width) for value, width in zip(line, widths)).rstrip())


def inspect(genome: Genome):
    def flag(value):
        return "yes" if value else "no"

    print("Neuron registry")
    _table(
        ("Type", "Accepts", "Emits", "Input port", "Output port", "Max in", "Max out"),
        ((name, ", ".join(n.accepts), n.emits, flag(n.input_port), flag(n.output_port),
          str(n.max_in), str(n.max_out)) for name, n in genome.neuron_types.items()),
    )
    print()
    for name, neuron in genome.neuron_types.items():
        print(f"{name}  {neuron.role}")
    print("\nAllowed directed connections")
    _table(
        ("Source", "Target", "Effect", "Initialize", "Grow", "Prune", "Self", "Memory policy"),
        ((r.source, r.target, r.effect, flag(r.initialize), flag(r.grow), flag(r.prune),
          flag(r.allow_self), r.memory or "fixed") for r in genome.connections.values()),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate and inspect a temper genome.")
    parser.add_argument("command", choices=("validate", "inspect"))
    parser.add_argument("genome", metavar="GENOME", help="path to the JSON genome")
    args = parser.parse_args(argv)
    try:
        genome = load_genome(args.genome)
    except (ValueError, OSError) as error:
        print(f"{args.genome}: {error}", file=sys.stderr)
        return 1
    if args.command == "inspect":
        inspect(genome)
    else:
        print(f"Valid genome (neuron types: {len(genome.neuron_types)}, "
              f"connection rules: {len(genome.connections)}, memory policies: {len(genome.memory_policies)}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
