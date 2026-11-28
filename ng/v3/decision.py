"""Read the champion's first decision from a disposable copy of each saved state."""
import csv
import gzip
import json
from .experiment import OUT, UNPACK
from .verify import read_case


def main():
    champ = json.loads((OUT/"manifest.json").read_text())["champion"]
    rows = []
    for path in sorted((OUT/"cases").glob("*_"+champ)):
        if not (path/"results.json.gz").exists():
            continue
        result = read_case(path)
        if not result["strict"]:
            continue
        snaps = UNPACK(gzip.decompress((path/"checkpoints.pkl.gz").read_bytes()))
        _, hot_room = UNPACK(snaps["pre"])
        agent, previous_room = UNPACK(snaps["post"])
        chosen = int(agent.choose(hot_room.obs))
        assert chosen == result["branches"]["immediate"]["first"]
        ac = result["ac"]
        raw = float(agent.last_pred_outcomes[ac,0])
        toggle = float(agent.wm_bistable[ac])
        scale = 1-2*agent.g["wm_toggle_mod"]*toggle
        rows.append(dict(panel=result["panel"],ac=ac,chosen=chosen,ac_on_previous=int(previous_room.devices[0]),
                         ac_on_return=int(hot_room.devices[0]),toggle=toggle,raw_predicted_dt=raw,
                         toggle_multiplier=scale,signed_predicted_dt=raw*scale,
                         ac_motor_spikes=agent.last_motor_counts[ac],total_motor_spikes=sum(agent.last_motor_counts)))
    report = OUT/"report"
    report.mkdir(exist_ok=True)
    with (report/"decision.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__ == "__main__":
    main()
