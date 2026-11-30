import json
import sys
import time
from pathlib import Path


def watch(directory, started):
    while True:
        status = json.loads((directory / "status.json").read_text())
        if status["started"] != started or status["status"] in {"paused", "complete", "failed"}:
            return
        if 3 in status["mastered"]:
            (directory / "STOP").touch()
            print(f"{directory.name} stop requested at generation {status['generation']}", flush=True)
            return
        if status["phase"] != "training":
            return
        time.sleep(0.25)


if __name__ == "__main__":
    watch(Path(sys.argv[1]), float(sys.argv[2]))
