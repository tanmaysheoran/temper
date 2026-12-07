"""Cold-start reference policies. Only Oracle receives a privileged permutation."""
import json
import numpy as np
from .model import Hybrid, DEFAULT_GENOME, rng_dump


class Lookup:
    """Explicit overwrite memory indexed by button and observed power."""
    def __init__(self):
        self.table = {}
        self.stats = dict(reads=0,writes=0,ops=0,updates=0,weight_change=0.,replay=0)

    def learn(self, obs, a, out, context=0.):
        key=(int(a),int(obs[3]))
        old=self.table.get(key,np.zeros(5))
        self.stats['weight_change']+=float(np.abs(old-out).sum())
        self.table[key]=np.array(out).copy()
        self.stats['writes']+=1
        self.stats['updates']+=5
        self.stats['ops']+=1

    def predict(self, obs, a, context=0.):
        key=(int(a),int(obs[3]))
        self.stats['reads']+=1
        self.stats['ops']+=1
        return self.table.get(key,np.zeros(5)).copy(),float(key in self.table)

    def offline(self, steps):
        pass

    def state(self):
        return dict(keys=np.array(list(self.table),int).reshape(-1,2),
                    vals=np.array(list(self.table.values()),float).reshape(-1,5),
                    stats=np.array(json.dumps(self.stats)))

    def restore(self,state):
        self.table={tuple(k):v.copy() for k,v in zip(state['keys'],state['vals'])}
        self.stats=json.loads(str(state['stats']))


class Quiet:
    def __init__(self,n):
        self.n=n
        self.stats=dict(spikes=0,ops=0,updates=0,weight_change=0.,rewires=0)

    def tick(self,obs,a,r):
        return np.zeros(self.n)

    def state(self):
        return {}

    def restore(self,data):
        pass


class Reference:
    """Tabular Q or single-hidden-layer tanh Q network with online semi-gradient TD."""
    def __init__(self, name, g, seed, n, mapping=None):
        self.name,self.n,self.g=name,n,g
        self.rng=np.random.default_rng(seed)
        self.oracle=np.array(mapping) if name=='oracle' else np.empty(0,int)
        self.last_event={}
        self.stats=dict(ops=0,updates=0,weight_change=0.,spikes=0)
        self.table=np.zeros((9,3,2**(n-1),n)) if name=='tabular' else np.empty(0)
        d=5+n-1
        self.W=self.rng.normal(0,.17,(d,16)) if name=='ann' else np.empty((0,0))
        self.V=self.rng.normal(0,.12,(17,n)) if name=='ann' else np.empty((0,0))
        self.reset_episode()

    def reset_episode(self):
        self.slope=0.
        self.parity=np.zeros(self.n-1,int)

    def _key(self,obs):
        return (int(np.digitize(obs[0],[18,21,23,24,25,27,32,40])),int(np.digitize(self.slope,[-.15,.15])),
                int(self.parity @ (2**np.arange(self.n-1))))

    def _forward(self,obs):
        x=np.r_[np.clip((obs[0]-24)/16,-3,3),np.tanh(self.slope),obs[1:3],self.parity,1.]
        h=np.r_[np.tanh(x@self.W),1.]
        self.stats['ops']+=self.W.size+self.V.size
        return x,h,h@self.V

    def choose(self,obs):
        if self.name=='random':
            return int(self.rng.integers(self.n))
        if self.name=='oracle':
            if obs[3] < .5 and np.any(self.oracle==4):
                return int(np.flatnonzero(self.oracle==4)[0]) + 1
            ac=int(np.flatnonzero(self.oracle==0)[0])
            heater=int(np.flatnonzero(self.oracle==1)[0])
            predicted=obs[0]+.85*self.slope
            if self.parity[heater]:
                return heater+1 if predicted>=23.8 else 0
            if self.parity[ac]:
                return ac+1 if predicted<=24.35 else 0
            if predicted>=24.65 or obs[0]>=24.55:
                return ac+1
            return heater+1 if predicted<=23.25 or obs[0]<=23.3 else 0
        scores=self.table[self._key(obs)] if self.name=='tabular' else self._forward(obs)[2]
        if self.rng.random()<self.g['exploration']:
            return int(self.rng.integers(self.n))
        return int(np.argmax(scores+self.rng.uniform(0,1e-6,self.n)))

    def observe(self,obs,a,after,r):
        if self.name=='tabular':
            key=self._key(obs)
        if self.name=='ann':
            x,h,q=self._forward(obs)
        if a:
            self.parity[a-1]^=1
        self.slope=float(after[0]-obs[0])
        if self.name=='tabular':
            error=np.tanh(r/20)+.9*self.table[self._key(after)].max()-self.table[key][a]
            change=.24*error
            self.table[key][a]+=change
            self.stats['ops']+=self.n+2
            self.stats['updates']+=1
            self.stats['weight_change']+=abs(change)
        elif self.name=='ann':
            error=np.tanh(r/20)+.9*self._forward(after)[2].max()-q[a]
            step=.018*np.clip(error,-1,1)
            dW=step*np.outer(x,(1-h[:-1]**2)*self.V[:-1,a])
            dV=step*h
            self.W+=dW
            self.V[:,a]+=dV
            self.stats['updates']+=dW.size+dV.size
            self.stats['ops']+=2*dW.size+2*dV.size
            self.stats['weight_change']+=float(np.abs(dW).sum()+np.abs(dV).sum())

    def state(self):
        return dict(W=self.W.copy(),V=self.V.copy(),table=self.table.copy(),oracle=self.oracle.copy(),
            parity=self.parity.copy(),slope=np.array(self.slope),rng=rng_dump(self.rng),
            stats=np.array(json.dumps(self.stats)))

    def restore(self,data):
        for k in ('W','V','table','oracle','parity'):
            setattr(self,k,data[k].copy())
        self.slope=float(data['slope'])
        self.rng.bit_generator.state=json.loads(str(data['rng']))
        self.stats=json.loads(str(data['stats']))


ABLATIONS={'no_fast':'fast','no_slow':'slow','no_reward':'reward_modulation','no_recurrence':'recurrence',
           'no_structural':'structural','no_inhibition':'inhibition','no_eligibility':'eligibility','no_replay':'replay'}
MODELS=['random','oracle','tabular','ann','stdp','rstdp','lookup','fast','fast_slow','evolved']

def make_agent(model,g,seed,n=5,flags=None,mapping=None):
    if model in ('random','oracle','tabular','ann'):
        return Reference(model,g,seed,n,mapping)
    opts=dict(flags or {})
    if model in ABLATIONS:
        opts[ABLATIONS[model]]=False
    if model in ('stdp','rstdp','hebbian','homeostatic','three_factor'):
        opts.update(rule=model,policy_only=True, fast=False,slow=False)
    if model=='fast':
        opts['slow']=False
    if model=='amnesia':
        opts.update(fast=False,slow=False)
    agent=Hybrid(g,seed,n,opts)
    if model=='lookup':
        agent.circuit=Quiet(n)
        agent.memory=Lookup()
    return agent
