"""Command line for the V3.1 training run and the frozen one-room matchup."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    train_parser = sub.add_parser("train", help="train or resume from the last complete checkpoint")
    train_parser.add_argument("directory", type=Path)
    train_parser.add_argument("--stop-after", type=int, help="pause after this many completed generations")
    for name, help_text in (("compare", "lock one unseen room and compare the frozen controllers"),
                            ("replay", "verify the saved match and both traces")):
        sub.add_parser(name, help=help_text).add_argument("directory", type=Path)
    sub.add_parser("verify-record", help="reproduce the V3 champion's historical endurance run")
    args = parser.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from .match import compare, replay, verify_record
    from .train import train
    try:
        if args.action == "train":
            train(args.directory, args.stop_after)
            return
        if args.action == "verify-record":
            result = verify_record()
        else:
            result = {"compare": compare, "replay": replay}[args.action](args.directory)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
