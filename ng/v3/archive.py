"""Package frozen source, execution metadata and the exact seeds behind every case."""
import csv
import json
import platform
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from ng.v2.config import sanitize_genome_v2
from ng.v2.envs import derive_seed
from .experiment import OUT, digest, seed, write_json


def utc(ts):
    return datetime.fromtimestamp(ts,timezone.utc).isoformat()


def main():
    m = json.loads((OUT/"manifest.json").read_text())
    records = json.loads((OUT/"verified.json").read_text())
    last = json.loads((OUT/"progress.json").read_text())["last_complete_panel"]
    expected = {f"{i:04}_{g}" for i in range(last+1) for g in m["genomes"]}
    assert {r["case"] for r in records} == expected
    for name,checksum in m["sources"].items():
        assert digest(Path(name).read_bytes()) == checksum
    with (OUT/"room_seeds.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["panel","room","agent_seed","room_seed","L1_config_index","L1_config_seed","context_id","context_seed","probe_tie_seed"])
        for i in range(last+1):
            for k in range(21):
                idx = seed("config",i,k)
                ctx = 1+i*21+k
                writer.writerow([i,k,seed("agent",i),seed("room",i,k),idx,derive_seed("test_locked","room_cfg",1,idx),
                                 ctx,derive_seed("development","ctx_proto",ctx),seed("tie",i)])
    write_json(OUT/"effective_genomes.json",{g:sanitize_genome_v2(v["genome"]) for g,v in m["genomes"].items()})
    # Source tree for the exact simulator, drivers and downstream report.
    sources = sorted(Path("ng").rglob("*.py"))
    files = sources+[Path("configs/v2_overnight.yaml"),Path("pyproject.toml")]
    with tarfile.open(OUT/"source.tar.gz","w:gz") as tar:
        for p in files:
            tar.add(p)
    frozen = {str(p):digest(p.read_bytes()) for p in files}
    frozen["source.tar.gz"] = digest((OUT/"source.tar.gz").read_bytes())
    write_json(OUT/"source_hashes.json",frozen)
    started = (OUT/"manifest.json").stat().st_mtime
    finished = max((OUT/"cases"/x/"results.json.gz").stat().st_mtime for x in expected)
    write_json(OUT/"completion.json",dict(run_id=OUT.name,balanced_starts=len(expected),last_verified_panel=last,
               main_start_utc=utc(started),last_case_utc=utc(finished),main_wall_seconds=finished-started,
               report_utc=utc((OUT/"report"/"report.md").stat().st_mtime),platform=platform.platform(),python=sys.version,
               workers=6,blas_threads=1,omp_threads=1,source_revision=m["revision"],numpy=m["numpy"],
               verified_file="verified.json",case_replay="0000_s4_g00081_i042",
               smoke_panel=1000,smoke_cases=len(list((OUT/"smoke"/"cases").glob("*/results.json.gz")))))
    print("Packaged",len(expected),"starts through panel",last)


if __name__ == "__main__":
    main()
