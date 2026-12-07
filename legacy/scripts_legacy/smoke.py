"""Persist early development evidence independently of the main selection and test."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import contextlib,json,uuid
from ng.store import ROOT,initialize,connect
from ng.evaluate import task,evaluate
from ng.baselines import MODELS
cfg=json.loads((ROOT/'configs/study.json').read_text())
root=ROOT/'runs'/('pilot-'+uuid.uuid4().hex)
initialize(root,cfg)
with contextlib.closing(connect(root)) as db:
    for model in MODELS:
        for seed in range(6):
            row=evaluate(task(root,cfg,'development','B',model,seed))
            db.execute('insert into episodes values('+','.join('?' for _ in row)+')',tuple(row.values()))
        db.commit()
    for m in MODELS:
        print(m,tuple(db.execute("select avg(json_extract(metrics,'$.success')),avg(json_extract(metrics,'$.maintenance')),avg(json_extract(metrics,'$.time_to_target')) from episodes where model=?",(m,)).fetchone()))
print(root)
