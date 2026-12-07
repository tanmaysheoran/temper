"""Exactly one independently seeded agent and one archived lifetime per task."""
import json
import time
import uuid
from pathlib import Path
from collections import defaultdict

import numpy as np

from .model import DEFAULT_GENOME, Room
from .baselines import make_agent, Lookup
from .probes import probe
from .store import Recorder, dump, npz, room_config, derive


def resources(agent):
    c=getattr(agent,'circuit',None)
    m=getattr(agent,'memory',None)
    spikes=int(getattr(c,'stats',{}).get('spikes',0))
    stats=[getattr(z,'stats',{}) for z in (c,m,agent)]
    totals={k:sum(s.get(k,0) for s in stats) for k in ('ops','updates','weight_change','rewires')}
    totals['spikes']=spikes
    totals['circuit_ops']=getattr(c,'stats',{}).get('ops',0)
    totals['memory_ops']=getattr(m,'stats',{}).get('ops',0)
    if hasattr(c,'pre'):
        stores=int(m.fast)+int(m.slow)
        edges=len(c.pre)
        capacity=m.capacity if stores else 0
        trainable=edges+capacity*6*stores
        totals.update(neurons=c.n+capacity,connections=trainable,parameters=trainable+(0 if agent.flags.get('policy_only') else agent.q.size),
                      fixed_projection_parameters=(m.gains.size+m.assemblies.size) if stores else 0)
    elif isinstance(m,Lookup):
        totals.update(neurons=0,connections=0,parameters=sum(v.size for v in m.table.values())+agent.q.size)
    else:
        totals.update(neurons=16 if agent.name=='ann' else 0,connections=agent.W.size+agent.V.size,parameters=agent.W.size+agent.V.size+agent.table.size)
    return totals

def thermal(agent,env,cfg,rec):
    rows=defaultdict(list)
    initial=env.obs.copy()
    errors=[]
    for t in range(cfg['reach_budget']+cfg['window']):
        before=env.obs.copy()
        a=agent.choose(before.copy())
        event=agent.last_event.copy()
        y,r=env.step(a)
        if 'forecast' in event:
            forecast=(event['forecast'][a]-before[0])/float(event.get('horizon', 2.4))
            errors.append(abs(forecast-(y[0]-before[0])))
        agent.observe(before,a,y.copy(),r)
        res=resources(agent)
        row=dict(obs=before,next_obs=y,action=a,reward=r,temperature=env.temp,
                 discomfort=(env.temp-24)**2,energy=env.energy,devices=env.devices.copy(),
                 memory_event=dump(agent.last_event),spikes=res['spikes'],ops=res['ops'],
                 updates=res['updates'],weight_change=res['weight_change'])
        for k,v in row.items(): rows[k].append(v)
        rec(agent,t)
    data={k:np.asarray(v) for k,v in rows.items()}
    data.update(initial_obs=initial,mapping=env.mapping.copy())
    temp=data['temperature']
    inside=(temp>=23)&(temp<=25)
    found=np.flatnonzero(inside[:cfg['reach_budget']])
    entry=int(found[0])+1 if len(found) else None
    maint=float(inside[entry:entry+cfg['window']].mean()) if entry is not None else 0.
    success=int(entry is not None and maint>=cfg['maintenance_threshold'])
    a=data['action']
    neutral=sum(bool(act and env.mapping[act-1] in (2,3)) for act in a)
    return dict(success=success,time_to_target=entry,maintenance=maint,time_in_range=int(sum(inside)),
        interactions=len(temp),active_to_target=int(np.count_nonzero(a[:entry if entry is not None else cfg['reach_budget']])),
        presses=int(np.count_nonzero(a)),unnecessary_actions=neutral,
        cumulative_discomfort=float(sum(data['discomfort'])),energy=env.energy,
        first_ac=next((i+1 for i,act in enumerate(a) if act and env.mapping[act-1]==0),None),
        prediction_mae=float(np.mean(errors)) if errors else None,
        failure='' if success else ('no entry within budget' if entry is None else 'maintenance below threshold'),**resources(agent)),data


def evaluate(task):
    start=time.perf_counter()
    folder=Path(task['root'])
    cfg=task['config']
    model,exp,seed=task['model'],task['experiment'],task['seed']
    n=6 if exp=='G' else 5
    g=task['genome']
    room=room_config(task['phase'],seed,exp)
    room.update(task.get('room_override',{}))
    ag=make_agent(model,g,task['agent_seed'],n,task['flags'],room['mapping'] if model=='oracle' else None)
    if 'donor' in task:
        # Match innate topology and projection across intervention and paired control.
        default_keys = ('c_pre','c_post','c_initial_weight','c_weight','c_delay','c_excitatory',
                        'c_min_weight','c_max_weight','c_plasticity_rate','c_decay_rate',
                        'm_assemblies','m_gains','m_fast_weights','m_slow_weights')
        keys = task.get('donor_keys', default_keys)
        with np.load(task['donor'],allow_pickle=False) as donor:
            live=ag.state()
            for key in keys:
                if key in donor and key in live:
                    live[key]=donor[key].copy()
            if 'c_pre' in keys and 'c_pre' in live:
                e = len(live['c_pre'])
                for zkey in ('c_age','c_transmissions','c_edge_trace','c_eligibility',
                             'c_weight_delta','c_arrivals','c_rewired'):
                    if zkey in live:
                        live[zkey] = np.zeros(e, dtype=live[zkey].dtype)
        ag.restore(live)
    uid=uuid.uuid4().hex
    stem=folder/'artifacts'/uid
    npz(stem.with_suffix('.initial.npz'),ag.state())
    rec=Recorder(stem,task.get('record_every',cfg['record_every']),cfg['chunk'])
    if exp=='B':
        metrics,data=thermal(ag,Room(seed,room),cfg,rec)
    else:
        metrics,data=probe(exp,ag,seed,task['level'],dict(room,_recorder=rec))
        metrics.update(resources(ag))
    rec.flush()
    data['room_config']=np.array(dump(room))
    npz(stem.with_suffix('.npz'),data)
    npz(stem.with_suffix('.final.npz'),ag.state())
    flags=getattr(ag,'flags',task['flags'])
    return dict(id=task['id'],phase=task['phase'],experiment=exp,model=model,seed=seed,level=task['level'],
        agent_seed=task['agent_seed'],group_id=task['group_id'],gen=task['gen'],individual=task['individual'],
        genome=dump(g),flags=dump(flags),room_config=dump(room),metrics=dump(metrics),
        artifact=str(stem.relative_to(folder))+'.npz',seconds=time.perf_counter()-start)

def task(root,cfg,phase,exp,model,seed,group=0,level=0,genome=None,individual='',gen=-1,flags=None,agent_seed=None,**extra):
    g=DEFAULT_GENOME.copy() if genome is None else genome.copy()
    key='.'.join(map(str,(phase,exp,model,seed,level,gen,individual)))
    return dict(root=str(root),config=cfg,id=key,phase=phase,experiment=exp,model=model,seed=int(seed),
        group_id=int(group),level=int(level),genome=g,flags=flags or {},individual=individual,gen=gen,
        agent_seed=int(agent_seed if agent_seed is not None else derive('brain',group,seed)),**extra)
