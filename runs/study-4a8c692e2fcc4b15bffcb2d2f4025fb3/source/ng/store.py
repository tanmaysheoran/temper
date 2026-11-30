"""Deterministic split registry, crash-safe experiment archive, full neural recorder."""
from __future__ import annotations
import contextlib
import hashlib
import itertools
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def plain(v):
    if isinstance(v,np.ndarray): return v.tolist()
    if isinstance(v,np.generic): return v.item()
    if isinstance(v,Path): return str(v)
    raise TypeError(type(v).__name__)

def dump(v):
    return json.dumps(v,default=plain,sort_keys=True,allow_nan=False)

def derive(*parts):
    return int.from_bytes(hashlib.blake2s(dump(parts).encode(),digest_size=4).digest(),'little')

@lru_cache(maxsize=2)
def pools(master=False):
    n=4+int(master)
    perms=list(itertools.permutations(range(n)))
    rng=np.random.default_rng(20261128+n)
    ids=rng.permutation(len(perms))
    counts=(70,90) if master else (14,18)
    return {key:[perms[i] for i in part] for key,part in zip(('development','validation','test'),np.split(ids,counts))}

def split_mapping(phase,seed,master=False):
    phase={'selection':'development','control':'test'}.get(phase,phase)
    pool=pools(master)[phase]
    return list(pool[derive('mapping',seed)%len(pool)])

def room_config(phase,seed,experiment):
    rng=np.random.default_rng(derive('physics',seed))
    return dict(mapping=split_mapping(phase,seed,experiment=='G'), master=experiment=='G',
        ambient=float(rng.uniform(30,35)), leak=float(rng.uniform(.023,.042)),
        cooling=float(rng.uniform(1.5,2.0)), heating=float(rng.uniform(1.3,1.8)),
        inertia=float(rng.uniform(.15,.35)),noise=0.,delay=0,initial=44.)

def system_info():
    def capture(args):
        try: return subprocess.check_output(args,text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError): return None
    import importlib.metadata as meta
    deps={n:meta.version(n) for n in ('numpy','pytest','matplotlib','reportlab','markdown') if _installed(n)}
    ram=Path('/proc/meminfo').read_text().splitlines()[:5] if Path('/proc/meminfo').exists() else []
    source=hashlib.sha256()
    for p in sorted((ROOT/'ng').glob('*.py')): source.update(p.name.encode()+p.read_bytes())
    return dict(python=sys.version,platform=platform.platform(),cores=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count(),
        memory=ram,disk_free=shutil.disk_usage(ROOT).free,gpu=capture(['nvidia-smi','-L']),
        graphics_vendors=[p.read_text().strip() for p in Path('/sys/class/drm').glob('card[0-9]/device/vendor')],
        commit=capture(['git','-C',str(ROOT),'rev-parse','HEAD']),source_sha256=source.hexdigest(),dependencies=deps)

def _installed(name):
    import importlib.util
    return importlib.util.find_spec(name) is not None

SCHEMA="""
CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE episodes(id TEXT PRIMARY KEY,phase TEXT,experiment TEXT,model TEXT,seed INTEGER,level INTEGER,
agent_seed INTEGER,group_id INTEGER,gen INTEGER,individual TEXT,genome TEXT,flags TEXT,room_config TEXT,
metrics TEXT,artifact TEXT,seconds REAL);
CREATE INDEX episode_filter ON episodes(phase,experiment,model);
CREATE TABLE individuals(id TEXT PRIMARY KEY,gen INTEGER,parents TEXT,genome TEXT,mutation TEXT,fitness REAL,components TEXT,selected TEXT,seconds REAL);
CREATE TABLE generations(gen INTEGER PRIMARY KEY,population INTEGER,mean REAL,best REAL,worst REAL,variance REAL,diversity REAL,seconds REAL,champion TEXT,validation REAL,best_id TEXT,worst_id TEXT,checkpoint TEXT);
"""
def connect(path):
    db=sqlite3.connect(Path(path)/'study.sqlite',timeout=60)
    db.row_factory=sqlite3.Row
    return db

def initialize(path,config):
    path.mkdir(parents=True,exist_ok=False)
    for k in ('artifacts','checkpoints'): (path/k).mkdir()
    with contextlib.closing(connect(path)) as db:
        db.executescript(SCHEMA)
        db.executemany('insert into meta values(?,?)',[(k,dump(v)) for k,v in dict(config=config,system=system_info(),run_id=path.name,created=time.time()).items()])
        db.commit()
    atomic_json(path/'config.json',config)
    # Preserve executable scientific sources for replay even when the worktree changes.
    shutil.copytree(ROOT/'ng',path/'source'/'ng',ignore=shutil.ignore_patterns('__pycache__','web'))
    shutil.copy2(ROOT/'pyproject.toml',path/'source'/'pyproject.toml')

def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp-'+uuid.uuid4().hex)
    tmp.write_text(json.dumps(obj,default=plain,indent=2,allow_nan=False))
    os.replace(tmp,path)

def npz(path,values):
    tmp=path.with_suffix('.tmp-'+uuid.uuid4().hex)
    with tmp.open('wb') as f: np.savez_compressed(f,**values)
    os.replace(tmp,path)

class Recorder:
    def __init__(self,folder,freq,chunk):
        self.folder,self.freq,self.chunk=folder,freq,chunk
        self.frames=[]
        self.index=0
    def __call__(self,agent,t):
        if not self.freq or t%self.freq or not hasattr(getattr(agent,'circuit',None),'detail'): return
        self.frames.append(dict(agent.circuit.detail(),tick=np.array(t)))
        if len(self.frames)>=self.chunk: self.flush()
    def flush(self):
        if not self.frames: return
        self.folder.mkdir(exist_ok=True,parents=True)
        npz(self.folder/f'{self.index:05d}.npz',{k:np.stack([f[k] for f in self.frames]) for k in self.frames[0]})
        self.frames.clear()
        self.index+=1
