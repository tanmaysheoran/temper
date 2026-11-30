"""Observable interface, room physics, and a controller with no device labels."""
from __future__ import annotations

import json
import numpy as np
from .neural import Circuit, SynapticMemory

DEFAULT_GENOME = dict(sensory=20, recurrent=64, value=8, motor=8, memory_capacity=64,
    n_actions=5, density=.12, recurrent_density=.08, strength=.45, exc_fraction=.8,
    threshold=1., membrane_decay=.82, refractory=2, plasticity=.012, stdp_window=5.,
    eligibility_decay=.87, consolidation=.04, memory_decay=.001, structural_rate=.015,
    prune_threshold=.05, reward_strength=1., exploration=.10)
PHYSICS = dict(initial=44., ambient=32., leak=.033, inertia=.25, cooling=1.8,
               heating=1.6, noise=0., delay=0, master=False, power=True,
               energy=(1.2, 1.1, .06, .04), energy_penalty=0., action_penalty=0.)


class Room:
    """One observation per tick. Buttons toggle. Presses while unpowered have no effect."""
    def __init__(self, seed, config=None):
        self.config = c = {**PHYSICS, **(config or {})}
        self.rng = np.random.default_rng(seed)
        n = 4 + int(c['master'])
        self.mapping = np.array(c['mapping'] if 'mapping' in c else self.rng.permutation(n), int)
        if sorted(self.mapping.tolist()) != list(range(n)):
            raise ValueError("mapping must be a permutation")
        if not 0 <= c['inertia'] < 1 or not 0 <= c['leak'] <= 1 or c['noise'] < 0 or int(c['delay']) != c['delay'] or c['delay'] < 0:
            raise ValueError("invalid thermal dynamics")
        self.devices = np.zeros(4, bool)
        self.power = bool(c['power']) if c['master'] else True
        self.temp, self.velocity = float(c['initial']), 0.
        self.queue = [0] * int(c['delay'])
        self.energy = 0.
        self.obs = self._sense()

    def _sense(self):
        noise = self.rng.normal(0, self.config['noise']) if self.config['noise'] else 0.
        return np.array([self.temp + noise, *self.devices[2:], self.power], float)

    def step(self, a):
        if not isinstance(a,(int,np.integer)) or not 0 <= a <= len(self.mapping):
            raise ValueError("invalid button")
        c = self.config
        self.queue.append(int(a))
        executed = self.queue.pop(0)
        if executed:
            d = self.mapping[executed - 1]
            if d == 4:
                self.power = not self.power
                if not self.power:
                    self.devices[:] = False
            elif self.power:
                self.devices[d] = not self.devices[d]
        force = c['leak']*(c['ambient'] - self.temp) - self.devices[0]*c['cooling'] + self.devices[1]*c['heating']
        self.velocity = c['inertia']*self.velocity + (1-c['inertia'])*force
        self.temp += self.velocity
        cost = float(self.devices @ c['energy'])
        self.energy += cost
        before = self.obs
        self.obs = self._sense()
        reward = (before[0]-24)**2 - (self.obs[0]-24)**2 - cost*c['energy_penalty'] - (a!=0)*c['action_penalty']
        return self.obs.copy(), float(reward)


def rng_dump(rng):
    return np.array(json.dumps(rng.bit_generator.state))


def observed_outcome(before, after, r):
    return np.r_[after-before, float(r)]


class Hybrid:
    """Fixed action evaluator + associative sensory predictions + local spiking dynamics.

    Parity tracks the agent's own button presses. The action evaluator assumes toggles
    have opposite signed impulses in their two directions. No button starts with a
    thermal sign. A moving room supplies a recent slope as the wait forecast.
    """
    def __init__(self, g, seed, n_actions=5, flags=None):
        self.g = {**DEFAULT_GENOME, **g, 'n_actions':n_actions}
        self.flags = dict(flags or {})
        self.n = n_actions
        self.rng = np.random.default_rng(seed)
        # Independent child streams prevent ablations changing unrelated initial weights.
        cseed, mseed = self.rng.integers(2**32, size=2)
        self.circuit = Circuit(self.g, np.random.default_rng(cseed), self.flags.get('rule','three_factor'), self.flags)
        self.memory = SynapticMemory(self.g, np.random.default_rng(mseed), n_actions,
            fast=self.flags.get('fast',True), slow=self.flags.get('slow',True), replay=self.flags.get('replay',True))
        self.q = np.zeros((3,n_actions))
        self.steps = 0
        self.last_event = {}
        self.reset_episode()

    def reset_episode(self):
        self.parity = np.zeros(self.n)
        self.motor = np.zeros(self.n)
        self.slope = 0.
        self.integral = 0.
        self.pending = None
        self.last_event = {}
        if hasattr(self.circuit,'reset_transient'):
            self.circuit.reset_transient()

    def predict(self, obs, a, context=0.):
        return self.memory.predict(obs,int(a),context)

    def choose(self, obs):
        state = int(np.digitize(obs[0], [23,25]))
        choices = np.arange(self.n)
        if self.flags.get('policy_only'):
            score = self.motor + self.rng.gumbel(0,.16,self.n)
            if self.rng.random()<self.g['exploration']:
                return int(self.rng.integers(self.n))
            return int(np.argmax(score))
        # Standardized "press from off" representation shared by the two toggle directions.
        recalled = [self.predict(obs,a,self.slope) for a in choices]
        delta = np.array([v[0] for v,c in recalled])
        confidence = np.array([c for v,c in recalled])
        impulse = np.where(self.parity>0,-delta,delta)
        impulse[0] = 0.
        horizon = 1.25
        forecast = obs[0] + horizon*(self.slope + impulse)
        # Intrinsic preference, one-step learned action values and uncertainty bonus.
        score = -np.abs(forecast-24+self.integral) + .035*self.q[state] + .025*self.motor
        score[1:] -= .12
        # Two-step mental rollout through learned associative memory when an action
        # is predicted to toggle an enabling sensory context bit (e.g. master power).
        for a in range(1, self.n):
            v, c = recalled[a]
            if c > .25:
                signed = (1. - 2.*self.parity[a]) * v[:4]
                obs_next = obs.copy()
                obs_next[0] += signed[0]
                obs_next[1:4] = np.clip(obs[1:4] + signed[1:4], 0., 1.)
                if int(obs_next[3] >= .5) != int(obs[3] >= .5):
                    best2 = None
                    for a2 in range(1, self.n):
                        if a2 == a:
                            continue
                        v2, c2 = self.predict(obs_next, a2, 0.)
                        if c2 > .25:
                            f2 = obs[0] + horizon*(self.slope + impulse[a] + v2[0])
                            s2 = -abs(f2 - 24 + self.integral) - .22
                            if best2 is None or s2 > best2:
                                best2 = s2
                    if best2 is not None and best2 > score[a]:
                        score[a] = best2
                        forecast[a] = obs[0] + horizon*(self.slope + impulse[a])
        urgency = min(1., max(0., abs(obs[0]-24) - .65) / 4.35)
        score[1:] += urgency*1.15*(1-np.clip(confidence[1:],0,1))
        score += self.rng.uniform(0,.04,self.n)
        uncertainty = float(np.mean(1-np.clip(confidence[1:],0,1)))
        explore = self.rng.random() < self.g['exploration']*(.03 + .97*urgency*(.15 + .85*uncertainty))
        action = int(self.rng.integers(self.n)) if explore else int(np.argmax(score))
        self.last_event = dict(recall=delta.tolist(),confidence=confidence.tolist(),forecast=forecast.tolist(),
                               horizon=horizon,action_value=self.q[state].tolist(),explore=bool(explore), chosen=action)
        return action

    def observe(self, before, a, after, r):
        out = observed_outcome(before,after,r)
        state = int(np.digitize(before[0], [23,25]))
        self.motor = np.asarray(self.circuit.tick(after,int(a),float(r)))
        self.q[state,a] += .18*(np.tanh(r/20)-self.q[state,a])
        prior = self.parity[a]
        if a:
            self.parity[a] = 1 - prior
        # Local action trace for an isolated intervention. A later press replaces it.
        # Thermal credit uses a change of observed slope, avoiding steady drift credit.
        self.steps += 1
        formation = -1
        if a:
            self.pending = (before.copy(),int(a),float(prior),float(self.slope),0)
        if self.pending is not None:
            cue, button, parity, baseline, age = self.pending
            change = out.copy()
            change[0] -= baseline
            if age == 0 or abs(change[0])>.08 or np.any(change[1:4]):
                # Align switch-off samples to the same signed association.
                change[:4] *= (1-2*parity)
                gain = self.g['eligibility_decay']**age
                self.memory.learn(cue,button,change*gain,baseline)
                formation = button
            observed = abs(change[0])>.12 or np.any(change[1:4])
            self.pending = None if observed or age>=7 or not self.flags.get('eligibility',True) else (cue,button,parity,baseline,age+1)
        self.slope = float(out[0])
        self.integral = float(np.clip(.88*self.integral + .18*(np.clip(after[0]-24,-2.,2.)), -1.2, 1.2))
        if self.steps % 12 == 0:
            self.memory.offline(1)
        self.last_event = {**self.last_event, 'formation':formation, 'reward':float(r)}

    def instruction(self, obs, a, outcome):
        self.memory.learn(obs,a,np.array(outcome,float),0.)
        self.last_event = {'instruction':int(a),'formation':int(a)}

    def state(self):
        data = {f'c_{k}':v for k,v in self.circuit.state().items()}
        data.update({f'm_{k}':v for k,v in self.memory.state().items()})
        pending = self.pending
        data.update(q=self.q.copy(),parity=self.parity.copy(),motor=self.motor.copy(),
            integral=np.array(self.integral),slope=np.array(self.slope),steps=np.array(self.steps),rng=rng_dump(self.rng),
            pending=np.empty(0) if pending is None else np.r_[pending[0],pending[1:]],
            last_event=np.array(json.dumps(self.last_event)))
        return data

    def restore(self,data):
        self.circuit.restore({k[2:]:v for k,v in data.items() if k.startswith('c_')})
        self.memory.restore({k[2:]:v for k,v in data.items() if k.startswith('m_')})
        for k in ('q','parity','motor'):
            setattr(self,k,data[k].copy())
        self.slope,self.steps = float(data['slope']),int(data['steps'])
        self.rng.bit_generator.state = json.loads(str(data['rng']))
        self.last_event = json.loads(str(data['last_event']))
        self.integral=float(data.get('integral',0.))
        p=data['pending']
        self.pending = None if not len(p) else (p[:4].copy(),int(p[4]),float(p[5]),float(p[6]),int(p[7]))
