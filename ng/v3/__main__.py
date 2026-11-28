"""Resume the study and rebuild the verified evidence package."""
import os
import subprocess
import sys
from pathlib import Path

RUN = Path("runs/v3-return-e04ca71d-01")


def main():
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    RUN.mkdir(exist_ok=True)
    def run(module, *args):
        subprocess.run([sys.executable, "-m", "ng.v3."+module, *args], env=env, check=True)

    if not (RUN/"locked.json").exists():
        run("locked")
    run("experiment","--smoke")
    run("experiment")
    run("verify")
    run("analysis")
    run("archive")

if __name__ == "__main__":
    main()
